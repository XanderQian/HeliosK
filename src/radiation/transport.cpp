//---------------------------------------------------------------------------//
/*!
  \file transport.cpp
  \brief Cell-integrated implicit FLD, matter coupling and heat conduction.
*/
#include "radiation/transport.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include <yaml-cpp/yaml.h>

#include "laser/optics.hpp"
#include "linear_solver/conjugate_gradient.hpp"
#include "linear_solver/multigrid.hpp"
#include "math/compensated_sum.hpp"
#include "radiation/advection.hpp"
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
#include "linear_solver/conjugate_gradient_graph.hpp"
#endif

namespace heliosk
{
namespace radiation
{
using Values = linear::Values;
using Band = Transport::Band;
using Flux = finite_volume::FaceFlux<Band>;
constexpr Scalar diffusion_tolerance = 2.e-13;

Config parseInput( const YAML::Node& root )
{
    Config cfg;
    if ( const auto node = root["radiation"] )
    {
        cfg.enabled = node["enabled"].as<bool>( true );
        cfg.cuda_graph = node["cuda_graph"].as<bool>( cfg.cuda_graph );
        cfg.conduction = node["conduction"].as<bool>( false );
        cfg.groups = node["groups"].as<int>( 0 );
        cfg.opacity_table = node["opacity_table"].as<std::string>( "" );
        cfg.gray_opacity = node["gray_opacity"].as<Scalar>( cfg.gray_opacity );
        cfg.flux_limit = node["flux_limit"].as<Scalar>( cfg.flux_limit );
        cfg.vacuum_density =
            node["vacuum_density"].as<Scalar>( cfg.vacuum_density );
        if ( node["groups"] && cfg.groups < 1 )
            throw std::invalid_argument( "radiation.groups must be positive" );
        if ( node["gray_opacity"] && !cfg.opacity_table.empty() )
            throw std::invalid_argument(
                "Choose gray_opacity or opacity_table for radiation" );
    }
    return cfg;
}

//---------------------------------------------------------------------------//
/*!
  \brief Frozen single-temperature transport coefficients.

  In the degenerate limit use Wiedemann-Franz with a liquid Sn reference
  resistivity (4.8e-7 ohm m at 505 K) and a linear scattering rate. Transition
  at kT/E_F ~ 1 through a Drude-Sommerfeld collision rate to Spitzer-Harm.
  The Lee-More minimum mean free path is the Wigner-Seitz radius.
*/
struct Conductivity
{
    Scalar thermal, saturation;

    KOKKOS_INLINE_FUNCTION static Conductivity
    tin( Scalar rho, Scalar t, Scalar charge, Scalar flux_limit )
    {
        using namespace physics;
        constexpr Scalar tin_mass = tin_atomic_weight * atomic_mass;
        const Scalar ni = rho / tin_mass;
        const Scalar ne = ni * charge;
        if ( ne <= 0 )
            return { 0, 0 };
        const Scalar kt = boltzmann * t;
        const Scalar p = hbar * Kokkos::cbrt( 3 * pi * pi * ne );
        const Scalar ef = p * p / ( 2 * electron_mass );
        const Scalar w = kt * kt / ( kt * kt + ef * ef );
        const Scalar v = Kokkos::sqrt( ( 3 * kt + 2 * ef ) / electron_mass );
        const Scalar radius = Kokkos::cbrt( 3 / ( 4 * pi * ni ) );
        const Scalar log_lambda = laser::coulombLog(
            ne, t, charge, 0, laser::CoulombLog::Spitzer, 2 );
        const Scalar rate = Kokkos::min(
            v / radius,
            ( 1 - w ) * laser::drudeSommerfeld( ne, t, charge, 0 ) +
                w * laser::collisionFrequency( ne, t, charge, log_lambda ) );
        constexpr Scalar lorenz = 2.443e-8;
        const Scalar metal =
            lorenz * 505 / 4.8e-7 * ( ne * tin_mass / ( 6900 * 4 ) );
        const Scalar plasma =
            3.16 * ne * boltzmann * kt / ( electron_mass * rate );
        return { ( 1 - w ) * metal + w * plasma,
                 flux_limit * ne * kt * Kokkos::sqrt( kt / electron_mass ) };
    }
};

//---------------------------------------------------------------------------//
//! Per-cell temperature or frozen photon field, transport coefficients
//! and cell widths on each side of an adaptive face.
struct Medium
{
    using Field = mesh::Field<Scalar, Dim, 5>;
    Field::FieldValues properties;

    KOKKOS_INLINE_FUNCTION Scalar& operator()( Cell c, int m ) const
    {
        return properties( c.b, c.i, c.j, m );
    }

    KOKKOS_INLINE_FUNCTION Scalar heatConductance( Cell l, Cell r, int d ) const
    {
        const Scalar a = ( *this )( l, 1 ), b = ( *this )( r, 1 );
        if ( a <= 0 || b <= 0 )
            return 0;
        const Scalar classical =
            2 / ( ( *this )( l, 3 + d ) / a + ( *this )( r, 3 + d ) / b );
        const Scalar saturation =
            0.5 * ( ( *this )( l, 2 ) + ( *this )( r, 2 ) );
        const Scalar jump =
            Kokkos::abs( ( *this )( l, 0 ) - ( *this )( r, 0 ) );
        return jump > 0 ? Kokkos::min( classical, saturation / jump )
                        : classical;
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Integrated photon current per unit area, positive along the axis.

  Write r Q = c dt (E_L - E_R) as
  (r + sigma) Q_new = c dt (E_L - E_R) + sigma Q_old.
  The iteration term cancels at convergence, even for r = 0 on a flat
  transparent face. Both adjacent cells use the same signed current.
  Store Q in units of the current band's energy scale. A new Planck
  source rescales the predictor with the unknown. At convergence the
  source is fixed. Restricting normalized currents preserves tiny Wien
  tails before any multiplication by annular face areas.
*/
struct PhotonCurrent
{
    Scalar conductance, fraction, carried, previous;

    KOKKOS_INLINE_FUNCTION static PhotonCurrent interior( const Medium& medium,
                                                          Cell l, Cell r, int d,
                                                          Scalar area,
                                                          Scalar path )
    {
        const Scalar tau = 0.5 * ( medium( l, 3 + d ) * medium( l, 1 ) +
                                   medium( r, 3 + d ) * medium( r, 1 ) );
        const Scalar left = medium( l, 0 ), right = medium( r, 0 );
        const Scalar peak = Kokkos::max( left, right );
        const Scalar jump = peak > 0
                                ? 2 * ( Kokkos::abs( left - right ) / peak ) /
                                      ( 1 + Kokkos::min( left, right ) / peak )
                                : 0;
        // tau/lambda for the normal face jump. The scaled form avoids
        // squaring the tiny energy densities in the Wien tail.
        const Scalar resistance =
            3 * tau + ( jump > 0 ? jump * ( jump / ( 2 * tau + jump ) ) : 0 );
        const Scalar ratio =
            path * area / Kokkos::min( medium( l, 2 ), medium( r, 2 ) );
        constexpr Scalar eps = std::numeric_limits<Scalar>::epsilon();
        // Keep the integrated storage term resolvable in a row of
        // the diffusion operator. The carried current cancels this
        // iteration resistance at convergence, including in vacuum.
        const Scalar total = Kokkos::max( resistance, 512 * eps * ratio );
        return { path / total, resistance / total, 0, 0 };
    }
};

//! Old group fields remain untouched until all groups and matter converge.
struct RadiationBand
{
    Values absorption, emission, energy;
    Kokkos::View<PhotonCurrent****, Kokkos::LayoutRight> current;
};

struct ScaledResidual
{
    Values inverse, reaction, streaming;

    KOKKOS_INLINE_FUNCTION Scalar operator()( int index, Scalar residual ) const
    {
        const Scalar scaled = Kokkos::abs( residual ) * inverse( index );
        if ( !streaming.data() )
            return scaled;

        // A flat transparent face can dominate the diagonal D while
        // carrying no photons. Normalize the local energy balance by
        // storage, absorption and the free-streaming capacity of the faces.
        const Scalar balance = reaction( index ) + streaming( index );
        return Kokkos::max( scaled, Kokkos::abs( residual ) / balance );
    }
};

//---------------------------------------------------------------------------//
//! One off-diagonal coupling per pair of leaf cells. Apply differences
//! rather than subtracting large matrix products in transparent regions.
struct DiffusionStencil
{
    linear::Multigrid::Matrix matrix;
    Values reaction;

    KOKKOS_INLINE_FUNCTION Scalar apply( int n, const Values& p ) const
    {
        const Scalar x = p( n );
        Scalar sum = reaction( n ) * x;
        for ( int k = matrix.row( n ) + 1; k < matrix.row( n + 1 ); ++k )
            sum += matrix.value( k ) * ( p( matrix.column( k ) ) - x );
        return sum;
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Composite symmetric finite-volume diffusion on the current leaves.

  The reaction is integrated over each cell. Conductances and signed fluxes
  are per unit area so AdaptiveFluxSync restricts both with the same annular
  weights. A coarse cell couples to every touching fine cell with exactly
  its fine-side weight. The unknown and all matrix actions stay on device.
*/
class Diffusion
{
  public:
    Diffusion( const FlowMesh& mesh, int bands,
               [[maybe_unused]] bool cuda_graph,
               MPI_Comm spectrum = MPI_COMM_NULL )
        : grid( mesh.localGrid() )
        , _comm( mesh.globalGrid()->comm() )
        , _spectrum( spectrum )
        , _parallel( mesh.globalGrid()->commSize() > 1 )
        , _geometry{ mesh.blockCells()[0],
                     mesh.blockCells()[1],
                     mesh.haloWidth(),
                     mesh.blockCellSizes(),
                     mesh.physicalBoundaryMasks(),
                     mesh.radialIndices() }
        , _owned( mesh.numLocalBlocks() * _geometry.nx * _geometry.ny )
        , _medium( "transport_coefficients", grid )
        , _unknown( "diffusion_scalar", grid )
        , _conductance( grid )
        , _flux( grid )
        , _carried( grid )
        , _reaction( "diffusion_reaction", _owned )
        , _rhs( "diffusion_source", _owned )
        , _solution( "radiation_or_temperature", _owned )
        , _inverse( "diffusion_inverse", _owned )
        , _residual( "diffusion_residual", _owned )
        , _z( "preconditioned_residual", _owned )
        , _direction( "diffusion_direction", _owned )
        , _ap( "diffusion_action", _owned )
    {
        if ( mesh.haloWidth() < 1 )
            throw std::invalid_argument( "Diffusion requires a cell halo" );
        if ( bands )
        {
            _temperature = Values( "matter_temperature", _owned );
            _streaming = Values( "photon_streaming_volume", _owned );
            _increment = Values( "photon_energy_increment", _owned );
            _gain = Values( "absorbed_radiation", _owned );
            _tangent = Values( "radiation_temperature_response", _owned );
            _load = Values( "incident_and_emitted_energy", _owned );
            _blackbody = Values( "planck_energy", _owned );
            _transfer = Values( "group_heating", _owned );
            _slope = Values( "emission_slope", _owned );
            for ( int g = 0; g < bands; ++g )
                _bands.push_back(
                    { Values( "group_absorption", _owned ),
                      Values( "group_emission", _owned ),
                      Values( "trial_photon_energy", _owned ),
                      decltype( RadiationBand::current )(
                          "photon_current", mesh.numLocalBlocks(),
                          _geometry.nx + 1, _geometry.ny + 1, 2 ) } );
        }
        // Physical faces use a Robin conductance to a zero external state.
        Kokkos::deep_copy( _unknown.view(), 0. );
        if ( _spectrum != MPI_COMM_NULL )
        {
            MPI_Comm_rank( _spectrum, &_first_band );
            MPI_Comm_size( _spectrum, &_stride );
            // Each isochore is independent once absorption has been
            // summed. Evaluate it exactly once across the spectrum.
            for ( int g = 0; g < _stride; ++g )
            {
                const int start = std::int64_t( g ) * _owned / _stride;
                const int end = std::int64_t( g + 1 ) * _owned / _stride;
                _matter_offset.push_back( start );
                _matter_count.push_back( end - start );
            }
        }
        if ( !_parallel && bands )
        {
            // Each interior face is assembled once. For a hanging face
            // only the fine block supplies subfaces, including those whose
            // outward normal points towards a lower coordinate.
            using Kind = Cabana::Grid::AdaptiveNeighborKind;
            const auto& forest = *mesh.globalGrid();
            const auto& ratio = mesh.blockShape().refine_ratio;
            const auto& size = mesh.blockCells();
            const int nx = size[0], ny = size[1];
            _leaves.reserve( mesh.numLocalBlocks() );
            _edge = decltype( _edge )( "diffusion_face_index", _owned );
            auto index = Kokkos::create_mirror_view( _edge );
            Kokkos::deep_copy( index, -1 );
            for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            {
                const auto& block = forest.localLeaf( b );
                _leaves.push_back( { block.level, int( block.coord[0] ),
                                     int( block.coord[1] ), 0 } );
                for ( int d = 0; d < 2; ++d )
                    for ( int s = 0; s < 2; ++s )
                    {
                        std::array<int, 2> offset{};
                        offset[d] = 2 * s - 1;
                        const auto nb = forest.queryNeighbor( block, offset );
                        const int t = 1 - d;
                        const int stride = d ? 1 : ny;
                        const int start = s ? 0 : size[d] - 1;
                        const auto cell =
                            [&]( int leaf, int normal, int lateral )
                        {
                            return leaf * nx * ny + normal * stride +
                                   lateral * ( d ? ny : 1 );
                        };
                        for ( int i = 0; i < size[d]; ++i )
                        {
                            const bool seam = i == ( s ? size[d] - 1 : 0 );
                            if ( !seam && !s )
                                continue;
                            if ( seam && nb.kind != Kind::Coarser &&
                                 !( s && nb.kind == Kind::SameLevel ) )
                                continue;
                            for ( int j = 0; j < size[t]; ++j )
                            {
                                const int n = cell( b, i, j );
                                int other = n + stride;
                                if ( seam )
                                {
                                    const int across =
                                        nb.kind == Kind::Coarser
                                            ? ( nb.coarse_child_pos[t] *
                                                    size[t] +
                                                j ) /
                                                  ratio[t]
                                            : j;
                                    other = cell( nb.gid, start, across );
                                }
                                if ( n == other )
                                    continue;
                                index( n, 2 * d + s ) = _edges.size();
                                _edges.push_back( { n, other } );
                            }
                        }
                    }
            }
            Kokkos::deep_copy( _edge, index );
            _anchor = Values( "preconditioner_reaction", _owned );
            _coupling = Values( "integrated_conductance", _edges.size() );
            _stencil.reaction = Values( "reaction_and_escape", _owned );
            _multigrid.resize( bands );
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
            int driver = 0;
            if ( cuda_graph && cudaDriverGetVersion( &driver ) == cudaSuccess &&
                 driver >= 12040 )
                _cycle.resize( bands );
#endif
        }
    }

    //! Initialize each band at the local material temperature before any
    //! source splitting. Even transparent cells contain blackbody photons.
    Scalar equilibrium( const ConservedField& state, const EOSParams& params,
                        const OpacityTable& opacity,
                        const std::vector<Band>& bands )
    {
        using C = ModelType::ConservedIndex;
        const auto u = state.view();
        const auto cells = _geometry;
        const auto temperature = _solution, density = _rhs;
        Kokkos::parallel_for(
            "initial_matter_temperature", _owned, KOKKOS_LAMBDA( int n ) {
                const Cell c = cells.cell( n );
                const Scalar rho = u( c.b, c.i, c.j, C::rho );
                const Scalar mx = u( c.b, c.i, c.j, C::rhou );
                const Scalar my = u( c.b, c.i, c.j, C::rhou + 1 );
                const Scalar internal = u( c.b, c.i, c.j, C::E ) -
                                        0.5 * ( mx * mx + my * my ) / rho;
                temperature( n ) =
                    EOSType::temperature( rho, internal, params );
                density( n ) = 0;
            } );
        for ( int g = 0; g < opacity.groups(); ++g )
        {
            const auto photons = bands[g].view();
            Kokkos::parallel_for(
                "initial_planck_spectrum", _owned, KOKKOS_LAMBDA( int n ) {
                    const Cell c = cells.cell( n );
                    const Scalar energy =
                        opacity.planck( g, temperature( n ) ).energy;
                    photons( c.b, c.i, c.j, 0 ) = energy;
                    density( n ) += energy;
                } );
        }
        Scalar stored;
        Kokkos::parallel_reduce(
            "initial_photon_energy", _owned,
            KOKKOS_LAMBDA( int n, Scalar& sum ) {
                sum += density( n ) * cells.volume( cells.cell( n ) );
            },
            stored );
        return reduce( stored, MPI_SUM );
    }

    void exchange( ConservedField& state, const EOSParams& params, Scalar dt,
                   const Config& config, const OpacityTable& opacity,
                   const std::vector<Band>& bands, Scalar& stored,
                   Scalar& escaped );
    void conduct( ConservedField& state, const EOSParams& params, Scalar dt,
                  const Config& config );

    std::shared_ptr<FlowMesh::LocalGrid> grid;

  private:
    MPI_Comm _comm;
    MPI_Comm _spectrum;
    int _first_band = 0, _stride = 1;
    std::vector<int> _matter_count, _matter_offset;
    bool _parallel;
    Geometry _geometry;
    int _owned;
    Medium::Field _medium;
    //! Exchange both parts of the normalized photon energy in one halo.
    mesh::Field<Scalar, Dim, 2> _unknown;
    Flux _conductance, _flux, _carried;
    std::vector<RadiationBand> _bands;
    Values _temperature, _gain, _tangent, _load, _blackbody, _slope, _transfer;
    Values _streaming, _increment;
    Band::FieldValues _incident;
    Scalar _scale = 1;
    int _group = -1;
    Values _reaction, _rhs, _solution, _inverse, _residual, _z, _direction, _ap;
    std::vector<linear::Multigrid::Leaf> _leaves;
    std::vector<linear::Multigrid::Edge> _edges;
    std::vector<std::unique_ptr<linear::Multigrid>> _multigrid;
    Kokkos::View<int* [4]> _edge;
    Values _coupling, _anchor;
    DiffusionStencil _stencil;
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
    std::vector<std::unique_ptr<linear::ConjugateGradientGraph>> _cycle;
#endif

    Scalar reduce( Scalar value, MPI_Op op ) const
    {
        if ( _parallel )
            MPI_Allreduce( MPI_IN_PLACE, &value, 1, MPI_DOUBLE, op, _comm );
        return value;
    }

  public:
    // NVCC requires public methods enclosing device lambdas.
    Scalar refresh();
    Scalar precondition( bool multigrid );
    Scalar energy();
    void freeze( const ConservedField& state, const OpacityTable& opacity,
                 const Band& before, Scalar dt, Scalar vacuum, int group );
    bool exchangeBand( const OpacityTable& opacity, const Band& before,
                       int group, Scalar momentum, Scalar absolute,
                       Scalar& stored, Scalar& escaped );
    Scalar defect( bool projected = false );
    void faceCurrents( bool compensated );
    void evaluateFlux( const Values& x, const Values& increment = {} );
    void solve( Scalar scale, int group );
    void limitHeatFlux( const ConservedField& state, const EOSParams& params,
                        Scalar dt, Scalar scale, const Config& config );
};

//---------------------------------------------------------------------------//
void Diffusion::evaluateFlux( const Values& x, const Values& increment )
{
    const auto cells = _geometry;
    const auto u = _unknown.view();
    Kokkos::parallel_for(
        "diffusion_field", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            // A correction can be smaller than one ulp of the energy and
            // still carry a resolved current across a transparent face.
            // Retain the remainder as the origin of the next PCG correction.
            if ( increment.data() )
            {
                const auto energy = math::twoSum( x( n ), increment( n ) );
                x( n ) = energy.first;
                increment( n ) = energy.second;
            }
            u( c.b, c.i, c.j, 0 ) = x( n );
            u( c.b, c.i, c.j, 1 ) = increment.data() ? increment( n ) : 0;
        } );
    faceCurrents( increment.data() != nullptr );
}

//---------------------------------------------------------------------------//
void Diffusion::faceCurrents( bool compensated )
{
    const auto cells = _geometry;
    const auto u = _unknown.view();
    _unknown.fillGhosts( 1, ConstantProlongation<2>{}, []( int ) {} );
    const Faces weight( _conductance ), flux( _flux );
    Kokkos::parallel_for(
        "diffusion_flux", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell r = c.shift( d, s );
                    const Cell l = r.shift( d, -1 );
                    Scalar jump = u( l.b, l.i, l.j, 0 ) - u( r.b, r.i, r.j, 0 );
                    if ( compensated )
                        jump += u( l.b, l.i, l.j, 1 ) - u( r.b, r.i, r.j, 1 );
                    flux( r, d ) = weight( r, d ) * jump;
                }
        } );
    _flux.synchronize();
}

//---------------------------------------------------------------------------//
Scalar Diffusion::defect( bool projected )
{
    const auto u = _unknown.view();
    const auto r = _residual, rhs = _rhs, a = _reaction;
    const auto cells = _geometry;
    const Faces flux( _flux );
    const bool photons = _group >= 0;
    const ScaledResidual measure{ _inverse, _reaction,
                                  _group < 0 ? Values{} : _streaming };
    Scalar error;
    Kokkos::parallel_reduce(
        "diffusion_defect", _owned,
        KOKKOS_LAMBDA( int n, Scalar& peak ) {
            const Cell c = cells.cell( n );
            const Scalar x = u( c.b, c.i, c.j, 0 );
            const Scalar source =
                photons ? Kokkos::fma( -a( n ), u( c.b, c.i, c.j, 1 ),
                                       Kokkos::fma( -a( n ), x, rhs( n ) ) )
                        : rhs( n ) - a( n ) * x;
            const Scalar value = source - flux.integral( cells, c );
            if ( !projected )
                r( n ) = value;
            const Scalar e = measure( n, value );
            peak = Kokkos::isfinite( e )
                       ? Kokkos::max( peak, e )
                       : std::numeric_limits<Scalar>::infinity();
        },
        Kokkos::Max<Scalar>( error ) );
    return reduce( _owned ? error : 0, MPI_MAX );
}

//---------------------------------------------------------------------------//
Scalar Diffusion::refresh()
{
    evaluateFlux( _solution, _group < 0 ? Values{} : _increment );
    const Scalar error = defect();
    if ( _group < 0 || !( error <= diffusion_tolerance ) )
        return error;

    // Test the constant mode of the original group equation. Both the
    // iterated and the carried interior currents cancel after integration.
    // Diagonal scaling alone can hide a large loss in transparent regions.
    const auto x = _solution, a = _reaction, blackbody = _blackbody;
    const auto load = _load;
    const auto band = _bands[_group];
    const auto transfer = _transfer;
    const auto before = _incident;
    const auto cells = _geometry;
    const Faces weight( _conductance );
    const Scalar scale = _scale;
    Scalar imbalance, response, negative;
    Kokkos::parallel_reduce(
        "radiation_band_balance", _owned,
        KOKKOS_LAMBDA( int n, Scalar& source, Scalar& mass, Scalar& deficit ) {
            const Cell c = cells.cell( n );
            const Scalar candidate = Kokkos::max( 0., x( n ) );
            const Scalar energy = scale * candidate;
            const Scalar incident = before( c.b, c.i, c.j, 0 );
            // In LTE form A(E-B) before multiplying by a large opacity.
            // Retain small storage changes when emission and absorption
            // dwarf the change of photon energy.
            const Scalar heat =
                band.absorption( n ) == band.emission( n )
                    ? band.absorption( n ) * ( energy - blackbody( n ) )
                    : Kokkos::fma( band.absorption( n ), energy,
                                   -band.emission( n ) * blackbody( n ) );
            transfer( n ) = heat;
            Scalar escape = 0;
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s < 2; ++s )
                {
                    const Cell f = c.shift( d, s );
                    if ( cells.physical( f, d ) )
                        escape += cells.area( f, d ) * weight( f, d );
                }
            // A subnormal Wien tail cannot represent the PCG correction in
            // physical units. Project the normalized equation used by the
            // linear solve before rounding the group energy for storage.
            const Scalar balance =
                scale < std::numeric_limits<Scalar>::min()
                    ? Kokkos::fma( -( 1 + band.absorption( n ) ), candidate,
                                   load( n ) / scale )
                    : ( ( incident - energy ) - heat ) / scale;
            source += cells.volume( c ) * balance - escape * candidate;
            mass += ( a( n ) + escape ) * candidate;
            deficit = Kokkos::max( deficit, -x( n ) );
        },
        Kokkos::Sum<Scalar>( imbalance ), Kokkos::Sum<Scalar>( response ),
        Kokkos::Max<Scalar>( negative ) );
    imbalance = reduce( imbalance, MPI_SUM );
    response = reduce( response, MPI_SUM );
    negative = reduce( _owned ? negative : 0., MPI_MAX );
    if ( !( response > 0 ) || !std::isfinite( response ) ||
         !std::isfinite( imbalance ) || negative > diffusion_tolerance )
        throw std::runtime_error(
            "Radiation group " +
            std::to_string( _first_band + _stride * _group ) +
            " failed the photon positivity check" );
    const Scalar correction = imbalance / response;
    if ( correction == 0 && negative <= 0 )
        return error;
    if ( !( correction > -1 && std::isfinite( correction ) ) )
        throw std::runtime_error(
            "Invalid integrated photon balance in group " +
            std::to_string( _first_band + _stride * _group ) );
    // The synchronized face operator is linear on a fixed leaf forest.
    // Apply the global energy correction to the current itself. Subtracting
    // two separately rounded energies can perturb a tiny jump by a full
    // ulp of the energy. Clipping a negative entry is nonlinear and
    // requires a fresh flux evaluation.
    const bool scale_currents = negative <= 0;
    const Faces flux( _flux );
    const auto field = _unknown.view();
    const auto tail = _increment;
    Kokkos::parallel_for(
        "radiation_constant_mode", _owned, KOKKOS_LAMBDA( int n ) {
            const Scalar previous = Kokkos::max( 0., x( n ) );
            // Carry the same correction into absorption without first
            // rounding it away in a near-equilibrium photon energy.
            transfer( n ) = Kokkos::fma(
                correction, band.absorption( n ) * ( scale * previous ),
                transfer( n ) );
            const Scalar rem = previous > 0 ? tail( n ) : 0;
            const auto projected = math::twoSum(
                previous,
                Kokkos::fma( correction, previous, ( 1 + correction ) * rem ) );
            // Project only the field whose currents we are testing. PCG
            // needs its unprojected iterate and residual if this candidate
            // fails, in particular when clipping erases a tiny face jump.
            const Cell c = cells.cell( n );
            field( c.b, c.i, c.j, 0 ) = projected.first;
            field( c.b, c.i, c.j, 1 ) = projected.second;
            if ( scale_currents )
                flux.rescale( cells, c, correction );
        } );
    if ( scale_currents )
    {
        _unknown.fillGhosts( 1, ConstantProlongation<2>{}, []( int ) {} );
        _flux.synchronize();
    }
    else
        faceCurrents( true );
    // Test both residuals again with the projected fluxes and storage.
    return defect( true );
}

//---------------------------------------------------------------------------//
Scalar Diffusion::precondition( bool multigrid )
{
    const auto z = _z, r = _residual, inverse = _inverse;
    if ( multigrid )
        _multigrid[_group]->apply( r, z );
    Scalar local;
    Kokkos::parallel_reduce(
        "diffusion_preconditioned_residual", _owned,
        KOKKOS_LAMBDA( int n, Scalar& dot ) {
            if ( !multigrid )
                z( n ) = inverse( n ) * r( n );
            dot += z( n ) * r( n );
        },
        local );
    return reduce( local, MPI_SUM );
}

//---------------------------------------------------------------------------//
Scalar Diffusion::energy()
{
    const auto p = _direction, ap = _ap, a = _reaction;
    // Only the current search direction uses the compact action. refresh()
    // always reconstructs the true face fluxes for the energy balance.
    if ( !_multigrid.empty() && _group >= 0 )
    {
        const auto stencil = _stencil;
        Scalar dot;
        Kokkos::parallel_reduce(
            "diffusion_stencil_energy", _owned,
            KOKKOS_LAMBDA( int n, Scalar& sum ) {
                ap( n ) = stencil.apply( n, p );
                sum += p( n ) * ap( n );
            },
            dot );
        return dot;
    }
    evaluateFlux( _direction );
    const auto cells = _geometry;
    const Faces flux( _flux );
    Scalar local;
    Kokkos::parallel_reduce(
        "diffusion_quadratic_form", _owned,
        KOKKOS_LAMBDA( int n, Scalar& dot ) {
            ap( n ) = a( n ) * p( n ) + flux.integral( cells, cells.cell( n ) );
            dot += p( n ) * ap( n );
        },
        local );
    return reduce( local, MPI_SUM );
}

//---------------------------------------------------------------------------//
void Diffusion::solve( Scalar scale, int group )
{
    _group = group;
    _scale = scale;
    const auto cells = _geometry;
    const auto x = _solution, rhs = _rhs, a = _reaction, inverse = _inverse;
    const auto increment = group < 0 ? Values{} : _increment;
    const auto spectrum = group < 0 ? Values{} : _bands[group].energy;
    const Faces carried( _carried );
    const auto load = _load;
    const Faces weight( _conductance );
    const auto edge = _edge;
    const auto coupling = _coupling, anchor = _anchor;
    const auto reaction = _stencil.reaction;
    Kokkos::parallel_for(
        "diffusion_diagonal", _owned, KOKKOS_LAMBDA( int n ) {
            // Normalize each group separately so a small Wien tail cannot
            // underflow the quadratic form or be masked by a brighter group.
            // Start from the previous spectrum where it is still bounded
            // by this sweep's emission scale. A cooling Wien tail can
            // otherwise overflow when normalized by the new scale.
            if ( spectrum.data() && spectrum( n ) <= scale )
                x( n ) = spectrum( n );
            x( n ) /= scale;
            if ( increment.data() )
                increment( n ) = 0;
            const Cell c = cells.cell( n );
            rhs( n ) = group < 0 ? a( n ) * x( n )
                                 : cells.volume( c ) * ( load( n ) / scale ) -
                                       carried.integral( cells, c );
            if ( group < 0 || !edge.data() )
            {
                inverse( n ) =
                    1 / ( a( n ) + weight.integral( cells, c, true ) );
                return;
            }
            Scalar diagonal = a( n ), sum = 0;
            for ( int d = 0; d < 2; ++d )
            {
                const Cell upper = c.shift( d, 1 );
                const Scalar lo = cells.area( c, d ) * weight( c, d );
                const Scalar hi = cells.area( upper, d ) * weight( upper, d );
                sum += hi + lo;
                if ( edge( n, 2 * d ) >= 0 )
                    coupling( edge( n, 2 * d ) ) = lo;
                if ( edge( n, 2 * d + 1 ) >= 0 )
                    coupling( edge( n, 2 * d + 1 ) ) = hi;
                if ( cells.physical( upper, d ) )
                    diagonal += hi;
                if ( cells.physical( c, d ) )
                    diagonal += lo;
            }
            reaction( n ) = diagonal;
            // When diffusion dwarfs the local reaction, rounding can erase
            // the positive diagonal of a nearly isolated aggregate. Guard
            // only the preconditioner. The physical operator and its true
            // residual both keep the unmodified reaction and fluxes.
            anchor( n ) = Kokkos::max(
                diagonal, 16 * std::numeric_limits<Scalar>::epsilon() *
                              ( a( n ) + sum ) );
            inverse( n ) = 1 / ( a( n ) + sum );
        } );

    Scalar error = refresh();
    const auto iterate = group < 0 ? _solution : increment;
    const ScaledResidual measure{ _inverse, _reaction,
                                  group < 0 ? Values{} : _streaming };
    const bool multigrid =
        group >= 0 && !_multigrid.empty() && error > diffusion_tolerance;
    // Frozen opacities and face strengths give one operator per band.
    // Subsequent temperature sweeps change only the right-hand side.
    if ( multigrid )
    {
        auto& hierarchy = _multigrid[group];
        if ( !hierarchy )
        {
            linear::MultigridOptions options;
            options.prolongation = linear::Prolongation::Constant;
            hierarchy = std::make_unique<linear::Multigrid>();
            hierarchy->build( { cells.nx, cells.ny, 1 }, _leaves, _edges,
                              options, coupling );
            hierarchy->update( coupling, anchor );
        }
        _stencil.matrix = hierarchy->finest();
    }
    const int max_iterations = multigrid ? 8192 : 2048;
    int iterations;
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
    if ( multigrid && !_cycle.empty() )
    {
        if ( !_cycle[group] )
            _cycle[group] = std::make_unique<linear::ConjugateGradientGraph>();
        iterations = _cycle[group]->solve(
            *_multigrid[group], _stencil, measure, iterate, _residual, _z,
            _direction, _ap, error, diffusion_tolerance, max_iterations,
            [this]() { return refresh(); } );
    }
    else
#endif
        iterations = linear::conjugateGradient(
            _owned, iterate, _residual, _z, _direction, _ap,
            diffusion_tolerance, max_iterations, error,
            [this, multigrid]() { return precondition( multigrid ); },
            [this]() { return energy(); }, measure,
            [this]( Scalar local ) { return reduce( local, MPI_MAX ); },
            [this]() { return refresh(); } );
    if ( iterations < 0 )
    {
        // A Krylov breakdown may use infinity as a failure signal.
        // Report the same face and projected balance that gates acceptance.
        error = refresh();
        std::ostringstream message;
        if ( group < 0 )
            message << "Electron conduction";
        else
            message << "Radiation group " << _first_band + _stride * group;
        message << " PCG failed, scaled residual " << error;
        throw std::runtime_error( message.str() );
    }
}

//---------------------------------------------------------------------------//
//! Limit the converged heat flux, including fronts where the old temperature
//! was uniform. A reduction of inflow can cool the next donor, so recalculate
//! the saturation bounds from the conservative update until all faces agree.
//! Neither the initial state nor the time interval changes in these sweeps.
void Diffusion::limitHeatFlux( const ConservedField& state,
                               const EOSParams& params, Scalar dt, Scalar scale,
                               const Config& config )
{
    using C = ModelType::ConservedIndex;
    const auto u = state.view();
    const auto cells = _geometry;
    const Medium medium{ _medium.view() };
    const Faces flux( _flux );
    const Scalar vacuum = config.vacuum_density;
    const Scalar limit = config.flux_limit;
    const Scalar t_min = EOSType::minimumTemperature( params );
    for ( int sweep = 0; sweep < 64; ++sweep )
    {
        Kokkos::parallel_for(
            "heat_flux_bounds", _owned, KOKKOS_LAMBDA( int n ) {
                const Cell c = cells.cell( n );
                const Scalar rho = u( c.b, c.i, c.j, C::rho );
                const Scalar active = participation( rho, vacuum );
                medium( c, 0 ) = 0;
                medium( c, 1 ) = 1;
                if ( active == 0 )
                    return;
                const Scalar mx = u( c.b, c.i, c.j, C::rhou );
                const Scalar my = u( c.b, c.i, c.j, C::rhou + 1 );
                const Scalar thermal = u( c.b, c.i, c.j, C::E ) -
                                       0.5 * ( mx * mx + my * my ) / rho;
                const Scalar loss =
                    scale * flux.integral( cells, c ) / cells.volume( c );
                const Scalar t =
                    EOSType::temperature( rho, thermal - loss, params );
                const Scalar z = EOSType::meanCharge( rho, t, params );
                const Scalar sat =
                    Conductivity::tin( rho, t, z, limit ).saturation;
                medium( c, 0 ) = Kokkos::min( medium( c, 2 ), active * sat );
                if ( loss <= 0 )
                    return;
                const Scalar available =
                    thermal -
                    rho * EOSType::specificEnergy( rho, t_min, params );
                // Inflow may have been limited independently on an adjacent
                // face. In case of a deficit, bound all outgoing transfers
                // by the fraction of energy above the FEOS cold isotherm.
                if ( loss > available )
                    medium( c, 1 ) =
                        Kokkos::max( 0., ( 1 - 1.e-12 ) * available / loss );
            } );
        _medium.fillGhosts( 1, ConstantProlongation<5>{}, []( int ) {} );
        int limited;
        Kokkos::parallel_reduce(
            "limit_heat_flux", _owned,
            KOKKOS_LAMBDA( int n, int& count ) {
                const Cell c = cells.cell( n );
                for ( int d = 0; d < 2; ++d )
                    for ( int s = 0; s <= cells.last( c, d ); ++s )
                    {
                        const Cell r = c.shift( d, s );
                        if ( cells.physical( r, d ) )
                            continue;
                        const Cell l = r.shift( d, -1 );
                        // Fine faces determine the common coarse-face flux.
                        if ( medium( r.shift( d, s - 1 ), 3 + d ) <
                             cells.width( c.b, d ) )
                            continue;
                        Scalar& q = flux( r, d );
                        const Scalar sat =
                            0.5 * ( medium( l, 0 ) + medium( r, 0 ) );
                        const Scalar bound = Kokkos::min(
                            dt / scale * sat,
                            Kokkos::abs( q ) * medium( q > 0 ? l : r, 1 ) );
                        if ( Kokkos::abs( q ) > bound )
                        {
                            q = Kokkos::copysign( bound, q );
                            ++count;
                        }
                    }
            },
            limited );
        if ( reduce( limited, MPI_SUM ) == 0 )
            return;
        _flux.synchronize();
    }
    throw std::runtime_error( "Heat flux saturation did not converge" );
}

//---------------------------------------------------------------------------//
void Diffusion::freeze( const ConservedField& state,
                        const OpacityTable& opacity, const Band& before,
                        Scalar dt, Scalar vacuum, int group )
{
    const auto cells = _geometry;
    const auto u = state.view(), photons = before.view();
    const auto temperature = _temperature;
    const Medium medium{ _medium.view() };
    const auto band = _bands[group];
    const Scalar path = dt * physics::light_speed;
    const int frequency = _first_band + _stride * group;
    Kokkos::parallel_for(
        "freeze_group_opacity", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            const Scalar rho =
                u( c.b, c.i, c.j, ModelType::ConservedIndex::rho );
            const Scalar active = participation( rho, vacuum );
            const Opacity k =
                active > 0 ? opacity.at( frequency, rho, temperature( n ) )
                           : Opacity{};
            const Scalar density = active * rho;
            // Store absorption and emission per unit volume. Opacities and
            // the face limiter are frozen after deposition for the full step.
            band.absorption( n ) = path * density * k.absorption;
            band.emission( n ) = path * density * k.emission;
            band.energy( n ) = photons( c.b, c.i, c.j, 0 );
            medium( c, 0 ) = band.energy( n );
            medium( c, 1 ) = density * k.rosseland;
            medium( c, 2 ) = cells.volume( c ) * ( 1 + band.absorption( n ) );
            medium( c, 3 ) = cells.width( c.b, 0 );
            medium( c, 4 ) = cells.width( c.b, 1 );
        } );
    _medium.fillGhosts( 1, ConstantProlongation<5>{}, []( int ) {} );
    Kokkos::parallel_for(
        "freeze_photon_currents", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell f = c.shift( d, s );
                    auto& face = band.current( f.b, f.i - cells.halo,
                                               f.j - cells.halo, d );
                    if ( cells.physical( f, d ) )
                    {
                        // Marshak escape through half a cell in series with
                        // the vacuum boundary. The axis has zero area.
                        const Scalar tau =
                            medium( c, 1 ) * cells.width( c.b, d );
                        face = { path / ( 2 + 1.5 * tau ), 1, 0, 0 };
                    }
                    else if ( medium( f.shift( d, s - 1 ), 3 ) <
                                  cells.width( c.b, 0 ) ||
                              medium( f.shift( d, s - 1 ), 4 ) <
                                  cells.width( c.b, 1 ) )
                    {
                        // Fine subfaces supply both coefficients and currents.
                        face = { 0, 1, 0, 0 };
                    }
                    else
                        face = PhotonCurrent::interior(
                            medium, f.shift( d, -1 ), f, d, cells.area( f, d ),
                            path );
                }
        } );
}

//---------------------------------------------------------------------------//
bool Diffusion::exchangeBand( const OpacityTable& opacity, const Band& before,
                              int group, Scalar momentum, Scalar absolute,
                              Scalar& stored, Scalar& escaped )
{
    const auto cells = _geometry;
    const auto band = _bands[group];
    const auto photons = before.view();
    const auto temperature = _temperature, gain = _gain, tangent = _tangent;
    _incident = photons;
    const auto load = _load, blackbody = _blackbody, slope = _slope;
    const auto transfer = _transfer;
    const auto x = _solution, reaction = _reaction, inverse = _inverse;
    const Faces weight( _conductance ), carried( _carried );
    const int frequency = _first_band + _stride * group;
    Scalar scale, max_load;
    Kokkos::parallel_reduce(
        "multigroup_emission", _owned,
        KOKKOS_LAMBDA( int n, Scalar& peak, Scalar& largest ) {
            const Cell c = cells.cell( n );
            const Scalar volume = cells.volume( c );
            const Planck b = band.emission( n ) > 0
                                 ? opacity.planck( frequency, temperature( n ) )
                                 : Planck{};
            blackbody( n ) = b.energy;
            slope( n ) = band.emission( n ) * b.derivative;
            const Scalar e = photons( c.b, c.i, c.j, 0 );
            load( n ) = e + band.emission( n ) * b.energy;
            const Scalar diagonal = 1 + band.absorption( n );
            reaction( n ) = volume * diagonal;
            const Scalar initial =
                e == b.energy && band.emission( n ) == band.absorption( n )
                    ? e
                    : load( n ) / diagonal;
            // The normalization depends only on the current emission
            // equation and the incident photons, never on a prior iterate.
            x( n ) = initial;
            peak = e >= 0 && initial >= 0 && Kokkos::isfinite( initial )
                       ? Kokkos::max( peak, initial )
                       : std::numeric_limits<Scalar>::infinity();
            largest = Kokkos::max( largest, volume * load( n ) );
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell f = c.shift( d, s );
                    const auto& face = band.current( f.b, f.i - cells.halo,
                                                     f.j - cells.halo, d );
                    weight( f, d ) = face.conductance;
                    carried( f, d ) = face.carried;
                }
        },
        Kokkos::Max<Scalar>( scale ), Kokkos::Max<Scalar>( max_load ) );
    scale = reduce( _owned ? scale : 0., MPI_MAX );
    if ( !std::isfinite( scale ) )
        throw std::runtime_error( "Invalid radiation source in group " +
                                  std::to_string( frequency ) );
    if ( scale == 0 )
    {
        // A homogeneous group has the exact zero solution. An earlier
        // temperature iterate may have populated its Wien tail.
        Kokkos::deep_copy( band.energy, 0. );
        Kokkos::parallel_for(
            "dark_group_currents", band.current.size(), KOKKOS_LAMBDA( int i ) {
                auto& face = band.current.data()[i];
                face.previous = face.carried = 0;
            } );
        return false;
    }
    max_load = reduce( _owned ? max_load : 0., MPI_MAX );
    _conductance.synchronize();
    _carried.synchronize();
    solve( scale, group );

    // refresh() leaves the accepted normalized solution in _unknown,
    // including its adjacent block traces. Test the original face law
    // before extrapolating the next carried current.
    const auto solution = _unknown.view();
    const Faces flux( _flux );
    Scalar contained, lost;
    int changed;
    Kokkos::parallel_reduce(
        "photon_currents_and_exchange", _owned,
        KOKKOS_LAMBDA( int n, Scalar& total, Scalar& loss, int& status ) {
            const Cell c = cells.cell( n );
            const Scalar energy = scale * solution( c.b, c.i, c.j, 0 );
            band.energy( n ) = energy;
            const Scalar volume = cells.volume( c );
            total += volume * energy;
            // Approximate only the local response of the radiation solve.
            // The material residual below uses the full FEOS energy.
            gain( n ) += transfer( n );
            tangent( n ) += slope( n ) *
                            Kokkos::max( 0., 1 - volume * band.absorption( n ) *
                                                     inverse( n ) );
            for ( int d = 0; d < 2; ++d )
            {
                for ( int s = 0; s < 2; ++s )
                {
                    const Cell f = c.shift( d, s );
                    if ( cells.physical( f, d ) )
                        loss += cells.area( f, d ) * weight( f, d ) * energy;
                }
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell f = c.shift( d, s );
                    auto& face = band.current( f.b, f.i - cells.halo,
                                               f.j - cells.halo, d );
                    if ( face.fraction == 1 )
                        continue;
                    const Cell l = f.shift( d, -1 );
                    const Scalar left = solution( l.b, l.i, l.j, 0 );
                    const Scalar right = solution( f.b, f.i, f.j, 0 );
                    const Scalar p = face.conductance;
                    const Scalar q = flux( f, d ) + face.carried;
                    const Scalar next = ( 1 - face.fraction ) * q;
                    const Scalar tolerance =
                        p * absolute +
                        1.e-9 * ( p * ( scale * Kokkos::max( left, right ) ) +
                                  max_load / cells.area( f, d ) );
                    if ( !Kokkos::isfinite( next ) )
                    {
                        status = 2;
                        continue;
                    }
                    if ( Kokkos::abs( next - face.carried ) * scale >
                         tolerance )
                        status = Kokkos::max( status, 1 );
                    face.carried =
                        Kokkos::fma( momentum, next - face.previous, next );
                    face.previous = next;
                }
            }
            status = Kokkos::max( status, 0 );
        },
        Kokkos::Sum<Scalar>( contained ), Kokkos::Sum<Scalar>( lost ),
        Kokkos::Max<int>( changed ) );
    changed = static_cast<int>( reduce( _owned ? changed : 0, MPI_MAX ) );
    if ( changed == 2 )
        throw std::runtime_error( "Nonfinite photon current in group " +
                                  std::to_string( frequency ) );
    stored += contained;
    escaped += lost;
    return changed != 0;
}

//---------------------------------------------------------------------------//
void Diffusion::exchange( ConservedField& state, const EOSParams& params,
                          Scalar dt, const Config& config,
                          const OpacityTable& opacity,
                          const std::vector<Band>& bands, Scalar& stored,
                          Scalar& escaped )
{
    using C = ModelType::ConservedIndex;
    const auto u = state.view();
    const auto cells = _geometry;
    const auto temperature = _temperature, gain = _gain, tangent = _tangent;
    const auto streaming = _streaming;
    const int count = bands.size();
    const int first =
        _spectrum == MPI_COMM_NULL ? 0 : _matter_offset[_first_band];
    const int num_matter =
        _spectrum == MPI_COMM_NULL ? _owned : _matter_count[_first_band];
    const Scalar t_min = EOSType::minimumTemperature( params );
    const Scalar t_max = EOSType::maximumTemperature( params );
    const Scalar t2 = t_min * t_min;
    // A roundoff unit of the coldest LTE field, distributed over the bands.
    const Scalar absolute = std::numeric_limits<Scalar>::epsilon() *
                            radiation_constant * t2 * t2 / opacity.groups();
    Kokkos::parallel_for(
        "post_deposition_temperature", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            if ( n >= first && n < first + num_matter )
            {
                const Scalar rho = u( c.b, c.i, c.j, C::rho );
                const Scalar mx = u( c.b, c.i, c.j, C::rhou );
                const Scalar my = u( c.b, c.i, c.j, C::rhou + 1 );
                const Scalar thermal = u( c.b, c.i, c.j, C::E ) -
                                       0.5 * ( mx * mx + my * my ) / rho;
                temperature( n ) = EOSType::temperature( rho, thermal, params );
            }
            Scalar area = 0;
            for ( int d = 0; d < 2; ++d )
                area += cells.area( c, d ) + cells.area( c.shift( d, 1 ), d );
            streaming( n ) = physics::light_speed * dt * area;
        } );
    const auto share_temperature = [&]()
    {
        if ( _spectrum != MPI_COMM_NULL )
            MPI_Allgatherv( MPI_IN_PLACE, 0, MPI_DOUBLE, temperature.data(),
                            _matter_count.data(), _matter_offset.data(),
                            MPI_DOUBLE, _spectrum );
    };
    share_temperature();
    // A new opacity changes the aggregation. Discard captured pointers
    // before releasing their Galerkin matrices.
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
    for ( auto& cycle : _cycle )
        cycle.reset();
#endif
    for ( auto& hierarchy : _multigrid )
        hierarchy.reset();
    for ( int g = 0; g < count; ++g )
        freeze( state, opacity, bands[g], dt, config.vacuum_density, g );

    int restart = 0;
    for ( int iteration = 0; iteration < 1024; ++iteration )
    {
        // Every band sees the same temperature and pre-exchange spectrum.
        // The only coupling between the SPD blocks is through matter.
        Kokkos::deep_copy( gain, 0. );
        Kokkos::deep_copy( tangent, 0. );
        const int k = iteration - restart;
        const bool reset = iteration == 3 || iteration == 7 ||
                           iteration == 15 || iteration == 31 ||
                           iteration == 63;
        const Scalar momentum = reset ? 0. : k / ( k + 3. );
        if ( reset )
            restart = iteration + 1;
        Scalar retained = 0, outgoing = 0;
        int pending = -1;
        // Reverse the sweep at each endpoint. The last operator stays
        // hot and all groups still use the same temperature.
        const bool descending = _group == count - 1;
        std::string failure;
        try
        {
            for ( int i = 0; i < count; ++i )
            {
                const int g = descending ? count - 1 - i : i;
                if ( exchangeBand( opacity, bands[g], g, momentum, absolute,
                                   retained, outgoing ) )
                    pending = _first_band + _stride * g;
            }
        }
        catch ( const std::exception& error )
        {
            if ( _spectrum == MPI_COMM_NULL )
                throw;
            failure = error.what();
        }
        if ( _spectrum != MPI_COMM_NULL )
        {
            // No group shares a linear iteration with another. Only the
            // matter source and its temperature response couple the bands.
            int status[2] = { pending, failure.empty() ? -1 : _first_band };
            MPI_Allreduce( MPI_IN_PLACE, status, 2, MPI_INT, MPI_MAX,
                           _spectrum );
            if ( status[1] >= 0 )
            {
                int length = failure.size();
                MPI_Bcast( &length, 1, MPI_INT, status[1], _spectrum );
                failure.resize( length );
                MPI_Bcast( failure.data(), length, MPI_CHAR, status[1],
                           _spectrum );
                throw std::runtime_error( failure );
            }
            pending = status[0];
            // Each reduction leaves the rank's contiguous strip at
            // the beginning of the corresponding source array.
            for ( const auto& source : { gain, tangent } )
                MPI_Reduce_scatter( MPI_IN_PLACE, source.data(),
                                    _matter_count.data(), MPI_DOUBLE, MPI_SUM,
                                    _spectrum );
        }

        int changed;
        Kokkos::parallel_reduce(
            "matter_radiation_equilibrium", num_matter,
            KOKKOS_LAMBDA( int i, int& status ) {
                const int n = first + i;
                status = Kokkos::max( status, 0 );
                const Cell c = cells.cell( n );
                const Scalar rho = u( c.b, c.i, c.j, C::rho );
                const Scalar mx = u( c.b, c.i, c.j, C::rhou );
                const Scalar my = u( c.b, c.i, c.j, C::rhou + 1 );
                const Scalar total = u( c.b, c.i, c.j, C::E );
                const Scalar kinetic = 0.5 * ( mx * mx + my * my ) / rho;
                const Scalar initial = total - kinetic;
                const Scalar t = temperature( n );
                const Scalar residual =
                    iteration == 0
                        ? gain( i )
                        : gain( i ) - ( rho * EOSType::specificEnergy(
                                                  rho, t, params ) -
                                        initial );
                const Scalar capacity =
                    rho * EOSType::heatCapacity( rho, t, params );
                if ( !( Kokkos::isfinite( residual ) &&
                        Kokkos::isfinite( tangent( i ) ) && capacity > 0 &&
                        Kokkos::isfinite( capacity ) ) )
                {
                    status = 2;
                    return;
                }
                if ( Kokkos::abs( residual ) <= 1.e-7 * capacity * t &&
                     EOSType::inRange( rho, ( total + gain( i ) ) - kinetic,
                                       params ) )
                    return;
                // Only the radiation response is linearized. The FEOS
                // isochore includes every saturation and critical knot.
                Scalar trial = EOSType::exchangeTemperature(
                    rho, initial, gain( i ), t, tangent( i ), params );
                // Safeguard an out-of-table temperature iterate, keeping
                // the original energy, coefficients and physical dt fixed.
                if ( !Kokkos::isfinite( trial ) )
                    trial = 0.5 * ( t + ( residual > 0 ? t_max : t_min ) );
                if ( !( trial >= t_min && trial <= t_max ) || trial == t )
                {
                    status = 2;
                    return;
                }
                temperature( n ) = trial;
                status = Kokkos::max( status, 1 );
            },
            Kokkos::Max<int>( changed ) );
        if ( !num_matter )
            changed = 0;
        if ( _spectrum != MPI_COMM_NULL )
            MPI_Allreduce( MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX,
                           _spectrum );
        else
            changed = static_cast<int>( reduce( changed, MPI_MAX ) );
        if ( changed == 2 )
            throw std::runtime_error( "Radiation exchange left the FEOS table "
                                      "or stalled at iteration " +
                                      std::to_string( iteration + 1 ) );
        if ( changed || pending >= 0 )
        {
            if ( iteration == 1023 )
                throw std::runtime_error(
                    pending >= 0
                        ? "Photon currents did not converge for group " +
                              std::to_string( pending )
                        : "Multigroup FEOS exchange did not converge" );
            if ( changed )
                share_temperature();
            continue;
        }

        // Only a converged iterate changes the conserved state or budgets.
        // The first band returns the matter field to the hydro partition.
        const auto heating = _spectrum == MPI_COMM_NULL ? gain : _transfer;
        if ( _spectrum != MPI_COMM_NULL )
            MPI_Gatherv( gain.data(), num_matter, MPI_DOUBLE, heating.data(),
                         _matter_count.data(), _matter_offset.data(),
                         MPI_DOUBLE, 0, _spectrum );
        if ( _first_band == 0 )
            Kokkos::parallel_for(
                "radiation_heating", _owned, KOKKOS_LAMBDA( int n ) {
                    const Cell c = cells.cell( n );
                    u( c.b, c.i, c.j, C::E ) += heating( n );
                } );
        for ( int g = 0; g < count; ++g )
        {
            const auto photons = bands[g].view();
            const auto energy = _bands[g].energy;
            Kokkos::parallel_for(
                "converged_spectrum", _owned, KOKKOS_LAMBDA( int n ) {
                    const Cell c = cells.cell( n );
                    photons( c.b, c.i, c.j, 0 ) = energy( n );
                } );
        }
        if ( _spectrum != MPI_COMM_NULL )
        {
            Scalar energy[2] = { retained, outgoing };
            MPI_Allreduce( MPI_IN_PLACE, energy, 2, MPI_DOUBLE, MPI_SUM,
                           _spectrum );
            retained = energy[0];
            outgoing = energy[1];
        }
        stored = reduce( retained, MPI_SUM );
        escaped += reduce( outgoing, MPI_SUM );
        return;
    }
}

//---------------------------------------------------------------------------//
void Diffusion::conduct( ConservedField& state, const EOSParams& params,
                         Scalar dt, const Config& config )
{
    using C = ModelType::ConservedIndex;
    const auto u = state.view();
    const auto cells = _geometry;
    const Scalar vacuum = config.vacuum_density, limit = config.flux_limit;
    const Medium medium{ _medium.view() };
    const auto x = _solution, reaction = _reaction;
    const Scalar t_min = EOSType::minimumTemperature( params );
    Scalar local_scale;
    Kokkos::parallel_reduce(
        "electron_transport", _owned,
        KOKKOS_LAMBDA( int n, Scalar& peak ) {
            const Cell c = cells.cell( n );
            const Scalar rho = u( c.b, c.i, c.j, C::rho );
            const Scalar mx = u( c.b, c.i, c.j, C::rhou );
            const Scalar my = u( c.b, c.i, c.j, C::rhou + 1 );
            const Scalar internal =
                u( c.b, c.i, c.j, C::E ) - 0.5 * ( mx * mx + my * my ) / rho;
            const Scalar t = EOSType::temperature( rho, internal, params );
            const Scalar capacity =
                rho * EOSType::heatCapacity( rho, t, params );
            const Scalar available =
                internal - rho * EOSType::specificEnergy( rho, t_min, params );
            const Scalar z = EOSType::meanCharge( rho, t, params );
            const auto k = Conductivity::tin( rho, t, z, limit );
            // A large latent heat peak must not overestimate cooling
            // to the coldest isotherm of the FEOS table.
            const Scalar cv =
                t > t_min && available > 0
                    ? Kokkos::min( capacity, available / ( t - t_min ) )
                    : capacity;
            reaction( n ) = cells.volume( c ) * cv;
            x( n ) = t;
            const Scalar active = participation( rho, vacuum );
            medium( c, 0 ) = t;
            medium( c, 1 ) = active * k.thermal;
            medium( c, 2 ) = active * k.saturation;
            medium( c, 3 ) = cells.width( c.b, 0 );
            medium( c, 4 ) = cells.width( c.b, 1 );
            peak = t > 0 && Kokkos::isfinite( t )
                       ? Kokkos::max( peak, t )
                       : std::numeric_limits<Scalar>::infinity();
        },
        Kokkos::Max<Scalar>( local_scale ) );
    const Scalar scale = reduce( _owned ? local_scale : 0., MPI_MAX );
    if ( !( scale > 0 && std::isfinite( scale ) ) )
        throw std::runtime_error( "Invalid electron temperature" );
    _medium.fillGhosts( 1, ConstantProlongation<5>{}, []( int ) {} );
    const Faces weight( _conductance );
    Kokkos::parallel_for(
        "thermal_conductance", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell f = c.shift( d, s );
                    weight( f, d ) = cells.physical( f, d )
                                         ? 0
                                         : dt * medium.heatConductance(
                                                    f.shift( d, -1 ), f, d );
                }
        } );
    _conductance.synchronize();
    solve( scale, -1 );
    limitHeatFlux( state, params, dt, scale, config );

    const Faces flux( _flux );
    int invalid;
    Kokkos::parallel_reduce(
        "thermal_energy_balance", _owned,
        KOKKOS_LAMBDA( int n, int& bad ) {
            const Cell c = cells.cell( n );
            const Scalar rho = u( c.b, c.i, c.j, C::rho );
            if ( participation( rho, vacuum ) == 0 )
                return;
            Scalar& total = u( c.b, c.i, c.j, C::E );
            total -= scale * flux.integral( cells, c ) / cells.volume( c );
            const Scalar mx = u( c.b, c.i, c.j, C::rhou );
            const Scalar my = u( c.b, c.i, c.j, C::rhou + 1 );
            const Scalar internal = total - 0.5 * ( mx * mx + my * my ) / rho;
            if ( !EOSType::inRange( rho, internal, params ) )
                ++bad;
        },
        invalid );
    if ( reduce( invalid, MPI_SUM ) > 0 )
        throw std::runtime_error(
            "Electron conduction moved matter outside the FEOS table" );
}

//---------------------------------------------------------------------------//
/*!
  \brief Transpose the current leaf blocks from spatial to spectral ownership.

  Preserve each leaf's level, coordinates, halo, boundary conditions and
  space-filling curve position. A group owner applies the same block
  operator as a spatial rank. The frequency partition is rebuilt after
  adaptation, together with its face connections and Galerkin hierarchy.
*/
class SpectralPartition
{
  public:
    SpectralPartition( const FlowMesh& mesh, int bands )
        : _comm( mesh.globalGrid()->comm() )
        , _rank( mesh.globalGrid()->commRank() )
        , _ranks( mesh.globalGrid()->commSize() )
        , _owners( std::min( bands, _ranks ) )
        , _nx( mesh.blockCells()[0] )
        , _ny( mesh.blockCells()[1] )
        , _halo( mesh.haloWidth() )
    {
        const auto& grid = *mesh.globalGrid();
        if ( grid.numGlobalLeaves() >
             std::numeric_limits<int>::max() / _nx / _ny )
            throw std::overflow_error(
                "Spectral cell count exceeds the MPI index range" );
        for ( int p = 0; p < _ranks; ++p )
        {
            const auto& offsets = grid.rankOffsets();
            _offset.push_back( offsets[p] * _nx * _ny );
            _count.push_back( ( offsets[p + 1] - offsets[p] ) * _nx * _ny );
        }
        _local.resize( _count[_rank] );
        int first = 0;
        while ( first < _owners && owner( first ) != _rank )
            ++first;
        MPI_Comm_split( _comm, first < _owners ? 0 : MPI_UNDEFINED, _rank,
                        &_spectrum );
        if ( _spectrum == MPI_COMM_NULL )
            return;

        std::vector<FlowMesh::BlockId> leaves;
        leaves.reserve( grid.numGlobalLeaves() );
        for ( int b = 0; b < grid.numGlobalLeaves(); ++b )
            leaves.push_back( grid.globalLeaf( b ) );
        auto forest = std::make_shared<FlowMesh::GlobalGrid>(
            MPI_COMM_SELF, mesh.globalMesh(), grid.periodic(),
            std::move( leaves ) );
        FlowMesh domain( Cabana::Grid::createLocalGrid( forest, _halo ) );
        _state = ConservedField( "spectral_matter", domain.localGrid() );
        for ( int g = first; g < bands; g += _owners )
            _bands.emplace_back( "spectral_photons", domain.localGrid() );
        _diffusion = std::make_unique<Diffusion>( domain, _bands.size(), false,
                                                  _spectrum );
        _global.resize( grid.numGlobalLeaves() * _nx * _ny );
    }

    SpectralPartition( const SpectralPartition& ) = delete;
    SpectralPartition& operator=( const SpectralPartition& ) = delete;
    ~SpectralPartition()
    {
        if ( _spectrum != MPI_COMM_NULL )
            MPI_Comm_free( &_spectrum );
    }

    void exchange( ConservedField& state, const EOSParams& params, Scalar dt,
                   const Config& config, const OpacityTable& opacity,
                   const std::vector<Band>& bands, Scalar& stored,
                   Scalar& escaped )
    {
        const auto u = state.view();
        for ( int c = 0; c < ModelType::ConservedIndex::ncons; ++c )
        {
            gather( u, c, 0 );
            if ( _spectrum != MPI_COMM_NULL )
            {
                MPI_Bcast( _global.data(), _global.size(), MPI_DOUBLE, 0,
                           _spectrum );
                fill( _state.view(), c );
            }
        }
        const int count = opacity.groups();
        for ( int g = 0; g < count; ++g )
        {
            const int root = owner( g );
            gather( bands[g].view(), 0, root );
            if ( _rank == root )
                fill( _bands[g / _owners].view(), 0 );
        }

        Scalar totals[2] = {};
        std::string failure;
        if ( _spectrum != MPI_COMM_NULL )
        {
            try
            {
                _diffusion->exchange( _state, params, dt, config, opacity,
                                      _bands, totals[0], totals[1] );
            }
            catch ( const std::exception& error )
            {
                failure = error.what();
            }
        }
        // The frequency owners agree on success or failure before ranks
        // without a band enter any field scatters.
        int length = failure.size();
        MPI_Bcast( &length, 1, MPI_INT, 0, _comm );
        if ( length )
        {
            failure.resize( length );
            MPI_Bcast( failure.data(), length, MPI_CHAR, 0, _comm );
            throw std::runtime_error( failure );
        }
        MPI_Bcast( totals, 2, MPI_DOUBLE, 0, _comm );
        stored = totals[0];
        escaped += totals[1];
        constexpr int energy = ModelType::ConservedIndex::E;
        if ( _rank == 0 )
            extract( _state.view(), energy );
        scatter( u, energy, 0 );
        for ( int g = 0; g < count; ++g )
        {
            const int root = owner( g );
            if ( _rank == root )
                extract( _bands[g / _owners].view(), 0 );
            scatter( bands[g].view(), 0, root );
        }
    }

  private:
    MPI_Comm _comm, _spectrum = MPI_COMM_NULL;
    int _rank, _ranks, _owners, _nx, _ny, _halo;
    std::vector<int> _count, _offset;
    std::vector<Scalar> _local, _global;
    ConservedField _state;
    std::vector<Band> _bands;
    std::unique_ptr<Diffusion> _diffusion;

    int owner( int g ) const { return ( g % _owners ) * _ranks / _owners; }

    template <class Field>
    void gather( const Field& v, int c, int root )
    {
        for ( int n = 0; n < _count[_rank]; ++n )
            _local[n] = v( n / ( _nx * _ny ), _halo + n / _ny % _nx,
                           _halo + n % _ny, c );
        MPI_Gatherv( _local.data(), _count[_rank], MPI_DOUBLE, _global.data(),
                     _count.data(), _offset.data(), MPI_DOUBLE, root, _comm );
    }

    template <class Field>
    void fill( const Field& v, int c ) const
    {
        for ( std::size_t n = 0; n < _global.size(); ++n )
            v( n / ( _nx * _ny ), _halo + n / _ny % _nx, _halo + n % _ny, c ) =
                _global[n];
    }

    template <class Field>
    void extract( const Field& v, int c )
    {
        for ( std::size_t n = 0; n < _global.size(); ++n )
            _global[n] = v( n / ( _nx * _ny ), _halo + n / _ny % _nx,
                            _halo + n % _ny, c );
    }

    template <class Field>
    void scatter( const Field& v, int c, int root )
    {
        MPI_Scatterv( _global.data(), _count.data(), _offset.data(), MPI_DOUBLE,
                      _local.data(), _count[_rank], MPI_DOUBLE, root, _comm );
        for ( int n = 0; n < _count[_rank]; ++n )
            v( n / ( _nx * _ny ), _halo + n / _ny % _nx, _halo + n % _ny, c ) =
                _local[n];
    }
};

//---------------------------------------------------------------------------//
Transport::Transport( const Config& config )
    : _config( config )
    , _opacity( config.opacity_table.empty()
                    ? OpacityTable( config.gray_opacity )
                    : OpacityTable( config.opacity_table ) )
{
    if ( config.groups != 0 && config.groups != _opacity.groups() )
        throw std::invalid_argument(
            "radiation.groups does not match opacity" );
    if ( !( config.vacuum_density >= 0 &&
            std::isfinite( config.vacuum_density ) && config.flux_limit > 0 &&
            config.flux_limit <= 1 ) )
        throw std::invalid_argument(
            "Invalid radiation vacuum_density or flux_limit" );
}

Transport::~Transport() = default;

//---------------------------------------------------------------------------//
void Transport::regrid( const FlowMesh& mesh, const ConservedField& state,
                        const EOSParams& params )
{
    if ( _diffusion && _diffusion->grid == mesh.localGrid() )
        return;
    const bool initial = !_diffusion;
    if ( _config.enabled )
    {
        if ( !EOSType::valid( params ) ||
             state.layout()->localGrid() != mesh.localGrid() )
            throw std::invalid_argument(
                "Invalid radiation field or FEOS table" );
        std::vector<Band> next;
        for ( int g = 0; g < _opacity.groups(); ++g )
        {
            auto& band = next.emplace_back( "radiation_" + std::to_string( g ),
                                            mesh.localGrid() );
            if ( _diffusion )
                Cabana::Grid::transferAdaptiveArrayOnRegrid(
                    *_diffusion->grid, _groups[g].array(), *mesh.localGrid(),
                    band.array(), ConstantProlongation<1>{} );
        }
        _groups = std::move( next );
        _advection = std::make_unique<Advection>( mesh, _opacity.groups() );
    }
    _spectrum.reset();
    if constexpr ( std::is_same_v<MemorySpace, Kokkos::HostSpace> )
    {
        const auto& grid = *mesh.globalGrid();
        if ( !_groups.empty() && grid.commSize() > 1 )
            _spectrum =
                std::make_unique<SpectralPartition>( mesh, _groups.size() );
    }
    // The spatial partition still integrates conduction and initializes
    // LTE. Allocate trial photons only where the implicit exchange runs.
    _diffusion = std::make_unique<Diffusion>(
        mesh, _spectrum ? 0 : static_cast<int>( _groups.size() ),
        _config.cuda_graph );
    if ( initial && _config.enabled )
        _stored_energy =
            _diffusion->equilibrium( state, params, _opacity, _groups );
}

//---------------------------------------------------------------------------//
Scalar Transport::computeDt( const ConservedField& state, const FlowMesh& mesh,
                             const EOSParams& params, Scalar cfl ) const
{
    if ( !_advection )
        throw std::logic_error(
            "Radiation CFL requires an initialized spectrum" );
    return _advection->computeDt( state, mesh, params, _groups,
                                  _config.vacuum_density, cfl );
}

//---------------------------------------------------------------------------//
void Transport::stage( const ConservedField& state, ConservedField& rhs,
                       const finite_volume::FaceFlux<ConservedField>& mass,
                       const FlowMesh& mesh, const EOSParams& params, int stage,
                       Scalar dt )
{
    if ( !_advection )
        throw std::logic_error(
            "Radiation advection requires an initialized spectrum" );
    _advection->stage( state, rhs, mass, mesh, params, _opacity, _groups,
                       _config.vacuum_density, stage, dt, _stored_energy,
                       _advected_energy );
}

//---------------------------------------------------------------------------//
void Transport::advance( ConservedField& state, const FlowMesh& mesh,
                         const EOSParams& params, Scalar dt )
{
    if ( !( dt > 0 && std::isfinite( dt ) ) || !EOSType::valid( params ) ||
         state.layout()->localGrid() != mesh.localGrid() )
        throw std::invalid_argument( "Invalid FEOS transport state or step" );
    regrid( mesh, state, params );
    if ( _spectrum )
        _spectrum->exchange( state, params, dt, _config, _opacity, _groups,
                             _stored_energy, _escaped_energy );
    else if ( !_groups.empty() )
        _diffusion->exchange( state, params, dt, _config, _opacity, _groups,
                              _stored_energy, _escaped_energy );
    if ( _config.conduction )
        _diffusion->conduct( state, params, dt, _config );
}

} // namespace radiation
} // namespace heliosk
