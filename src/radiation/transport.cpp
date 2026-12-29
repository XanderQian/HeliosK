//---------------------------------------------------------------------------//
/*!
  \file transport.cpp
  \brief Cell-integrated implicit FLD, matter coupling and heat conduction.
*/
#include "radiation/transport.hpp"

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

#include "finite_volume/face_flux.hpp"
#include "laser/optics.hpp"
#include "linear_solver/conjugate_gradient.hpp"
#include "linear_solver/diffusion_multigrid.hpp"
#include "linear_solver/multigrid.hpp"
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
//! Piecewise constant prolongation is the adjoint of volume restriction.
//! Applying a nonlinear slope limiter to a Krylov direction would break PCG.
template <int Components>
struct ConstantProlongation
{
    KOKKOS_INLINE_FUNCTION bool operator()( const Scalar* ) const
    {
        return true;
    }

    template <class View>
    KOKKOS_INLINE_FUNCTION bool prolong( const View& v, int b, const int* cell,
                                         const Scalar*, Scalar* result ) const
    {
        for ( int m = 0; m < Components; ++m )
            result[m] = v( b, cell[0], cell[1], m );
        return true;
    }
};

//---------------------------------------------------------------------------//
struct Cell
{
    int b, i, j;

    KOKKOS_INLINE_FUNCTION Cell shift( int d, int side ) const
    {
        return { b, i + ( d == 0 ? side : 0 ), j + ( d == 1 ? side : 0 ) };
    }
};

struct Geometry
{
    int nx, ny, halo;
    Kokkos::View<Scalar**, Kokkos::LayoutRight> width;
    Kokkos::View<int**, Kokkos::LayoutRight> boundary;
    Kokkos::View<int*> radial;

    KOKKOS_INLINE_FUNCTION Cell cell( int index ) const
    {
        return { index / ( nx * ny ), halo + index / ny % nx,
                 halo + index % ny };
    }

    KOKKOS_INLINE_FUNCTION Scalar volume( Cell c ) const
    {
        Scalar v = width( c.b, 0 ) * width( c.b, 1 );
        if ( radial.data() )
            v *= 2 * physics::pi * ( radial( c.b ) + c.j + 0.5 ) *
                 width( c.b, 1 );
        return v;
    }

    KOKKOS_INLINE_FUNCTION bool last( Cell c, int d ) const
    {
        return d == 0 ? c.i + 1 == nx + halo : c.j + 1 == ny + halo;
    }

    KOKKOS_INLINE_FUNCTION bool physical( Cell face, int d ) const
    {
        const int index = ( d == 0 ? face.i : face.j ) - halo;
        return ( index == 0 && boundary( face.b, 2 * d ) ) ||
               ( index == ( d == 0 ? nx : ny ) &&
                 boundary( face.b, 2 * d + 1 ) );
    }

    KOKKOS_INLINE_FUNCTION Scalar area( Cell face, int d ) const
    {
        Scalar a = width( face.b, 1 - d );
        if ( radial.data() )
            a *= 2 * physics::pi *
                 ( radial( face.b ) + face.j + ( d == 1 ? 0. : 0.5 ) ) *
                 width( face.b, 1 );
        return a;
    }
};

//---------------------------------------------------------------------------//
struct Faces
{
    Band::FieldValues axial, lateral;

    explicit Faces( Flux& flux )
        : axial( flux.flux<0>().view() )
        , lateral( flux.flux<1>().view() )
    {
    }

    KOKKOS_INLINE_FUNCTION Scalar& operator()( Cell c, int d ) const
    {
        return d == 0 ? axial( c.b, c.i, c.j, 0 ) : lateral( c.b, c.i, c.j, 0 );
    }

    //! Net outward flux, or sum of incident conductances for Jacobi.
    KOKKOS_INLINE_FUNCTION Scalar integral( const Geometry& grid, Cell c,
                                            bool diagonal = false ) const
    {
        Scalar total = 0;
        for ( int d = 0; d < 2; ++d )
        {
            const Cell upper = c.shift( d, 1 );
            total +=
                grid.area( upper, d ) * ( *this )( upper, d ) +
                ( diagonal ? 1 : -1 ) * grid.area( c, d ) * ( *this )( c, d );
        }
        return total;
    }
};

//---------------------------------------------------------------------------//
//! Local temperature or group energy, conductivity or inverse photon mean
//! free path, saturation heat flux or photon gradient, and both cell widths.
struct Medium
{
    using Field = mesh::Field<Scalar, Dim, 5>;
    Field::FieldValues properties;

    KOKKOS_INLINE_FUNCTION Scalar& operator()( Cell c, int m ) const
    {
        return properties( c.b, c.i, c.j, m );
    }

    //! Conductance per unit area, with two half cells in series.
    KOKKOS_INLINE_FUNCTION Scalar conductance( Cell left, Cell right, int d,
                                               bool heat ) const
    {
        const Scalar a = ( *this )( left, 1 ), b = ( *this )( right, 1 );
        const Scalar hl = ( *this )( left, 3 + d ),
                     hr = ( *this )( right, 3 + d );
        const Scalar x = ( *this )( left, 0 ), y = ( *this )( right, 0 );
        const Scalar jump = Kokkos::abs( x - y );
        if ( heat )
        {
            if ( a <= 0 || b <= 0 )
                return 0;
            const Scalar classical = 2 / ( hl / a + hr / b );
            const Scalar sat =
                0.5 * ( ( *this )( left, 2 ) + ( *this )( right, 2 ) );
            return jump > 0 ? Kokkos::min( classical, sat / jump ) : classical;
        }
        // R = |delta E|/(tau E_face), hence |F|/(c E_face) = R lambda.
        // In the thin limit D/h = c E_face/|delta E| can exceed c.
        // A flat vacuum has no preferred direction. A newly emerging
        // front there sees the one-sided free-streaming conductance c/2.
        const Scalar tau = 0.5 * ( hl * a + hr * b );
        const Scalar slope = 0.25 * ( hl + hr ) *
                             ( ( *this )( left, 2 ) + ( *this )( right, 2 ) );
        const Scalar gradient =
            x + y > 0 ? 2 * Kokkos::max( jump, slope ) / ( x + y ) : 0;
        // If both attenuation and variation round away, the cells are
        // indistinguishable from a uniform transparent pair. Use the same
        // two-stream limit as in vacuum, including for weak Wien tails.
        // The difference of two rounded subnormal energies is uncertain
        // by one quantum even when the relative gradient is nonzero.
        const bool unresolved = Kokkos::max( jump, slope ) <=
                                std::numeric_limits<Scalar>::denorm_min();
        if ( 1 + tau == 1 && ( 1 + gradient == 1 || unresolved ) )
            return 0.5 * physics::light_speed;
        if ( gradient <= tau )
            return physics::light_speed * fluxLimiter( gradient / tau ) / tau;
        // Evaluate lambda(R)/tau using 1/R to cover tau = 0 exactly.
        const Scalar s = tau / gradient;
        return physics::light_speed / gradient * ( 1 + 2 * s ) /
               ( 1 + s * ( 3 + 6 * s ) );
    }
};

//---------------------------------------------------------------------------//
struct ScaledResidual
{
    Values inverse;

    KOKKOS_INLINE_FUNCTION Scalar operator()( int index, Scalar residual ) const
    {
        return Kokkos::abs( residual ) * inverse( index );
    }
};

//---------------------------------------------------------------------------//
//! The four neighbors and integrated face conductances of a uniform grid.
//! A missing neighbor supplies the zero exterior state of a Robin face.
//! The axis and insulated faces have zero conductance.
struct DiffusionStencil
{
    Kokkos::View<int* [4], Kokkos::LayoutLeft> neighbor;
    Kokkos::View<Scalar* [4], Kokkos::LayoutLeft> conductance;
    Values reaction;

    KOKKOS_INLINE_FUNCTION Scalar apply( int n, const Values& p ) const
    {
        const Scalar center = p( n );
        Scalar divergence = 0;
        for ( int d = 0; d < 2; ++d )
        {
            const int lo = neighbor( n, 2 * d );
            const int hi = neighbor( n, 2 * d + 1 );
            const Scalar lower = lo < 0 ? 0 : p( lo );
            const Scalar upper = hi < 0 ? 0 : p( hi );
            divergence += conductance( n, 2 * d + 1 ) * ( center - upper ) -
                          conductance( n, 2 * d ) * ( lower - center );
        }
        return reaction( n ) * center + divergence;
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
    Diffusion( const FlowMesh& mesh, [[maybe_unused]] bool cuda_graph )
        : grid( mesh.localGrid() )
        , _comm( mesh.globalGrid()->comm() )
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
        // Physical faces use a Robin conductance to a zero external state.
        Kokkos::deep_copy( _unknown.view(), 0. );
        // Long photon mean free paths make point Jacobi ineffective.
        // On a single uniform grid the integrated operator has one edge
        // per interior face, including across block and periodic seams.
        if ( !_parallel && mesh.maxLevel() == 0 && _owned >= 256 )
        {
            const auto grid = mesh.globalGrid();
            const int nx = _geometry.nx, ny = _geometry.ny;
            const bool rectangular =
                !grid->isPeriodic( 0 ) && !grid->isPeriodic( 1 );
            std::vector<linear::Multigrid::Leaf> leaves;
            std::vector<linear::Multigrid::Edge> edges;
            if ( !rectangular )
                _edge = decltype( _edge )( "diffusion_face_index", _owned );
            Kokkos::View<int*> cell;
            int height = 0;
            if ( rectangular )
            {
                for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
                    height = std::max(
                        height,
                        ( static_cast<int>( grid->localLeaf( b ).coord[1] ) +
                          1 ) *
                            ny );
                cell = Kokkos::View<int*>( "rectangular_cell", _owned );
            }
            auto host = Kokkos::create_mirror_view( cell );
            auto index = Kokkos::create_mirror_view( _edge );
            _stencil.reaction = _reaction;
            _stencil.neighbor =
                decltype( _stencil.neighbor )( "diffusion_neighbors", _owned );
            _stencil.conductance =
                decltype( _stencil.conductance )( "face_conductance", _owned );
            auto neighbor = Kokkos::create_mirror_view( _stencil.neighbor );
            Kokkos::deep_copy( neighbor, -1 );
            for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
            {
                const auto& block = grid->localLeaf( b );
                if ( !rectangular )
                    leaves.push_back( { 0, static_cast<int>( block.coord[0] ),
                                        static_cast<int>( block.coord[1] ),
                                        0 } );
                const int bx = grid->queryNeighbor( block, { 1, 0 } ).gid;
                const int by = grid->queryNeighbor( block, { 0, 1 } ).gid;
                for ( int i = 0; i < nx; ++i )
                    for ( int j = 0; j < ny; ++j )
                    {
                        const int n = ( b * nx + i ) * ny + j;
                        if ( rectangular )
                            host( ( block.coord[0] * nx + i ) * height +
                                  block.coord[1] * ny + j ) = n;
                        const int adjacent[2] = {
                            i + 1 < nx ? n + ny : bx * nx * ny + j,
                            j + 1 < ny ? n + 1 : ( by * nx + i ) * ny };
                        for ( int d = 0; d < 2; ++d )
                        {
                            if ( adjacent[d] >= 0 )
                            {
                                neighbor( n, 2 * d + 1 ) = adjacent[d];
                                neighbor( adjacent[d], 2 * d ) = n;
                            }
                            if ( rectangular )
                                continue;
                            index( n, d ) = -1;
                            if ( adjacent[d] >= 0 && adjacent[d] != n )
                            {
                                index( n, d ) = edges.size();
                                edges.push_back( { n, adjacent[d] } );
                            }
                        }
                    }
            }
            Kokkos::deep_copy( _stencil.neighbor, neighbor );
            _anchor = Values( "radiation_reaction_and_escape", _owned );
            if ( rectangular )
            {
                Kokkos::deep_copy( cell, host );
                _rectangular = std::make_unique<linear::DiffusionMultigrid>(
                    _owned / height, height, cell );
            }
            else
            {
                Kokkos::deep_copy( _edge, index );
                _coupling = Values( "integrated_conductance", edges.size() );
                _multigrid = std::make_unique<linear::Multigrid>();
                _multigrid->build( { nx, ny, 1 }, leaves, edges, {} );
            }
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
            int driver = 0;
            if ( cuda_graph && cudaDriverGetVersion( &driver ) == cudaSuccess &&
                 driver >= 12040 )
                _cycle = std::make_unique<linear::ConjugateGradientGraph>();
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

    void advance( ConservedField& state, const EOSParams& params, Scalar dt,
                  const Config& config, const OpacityTable& opacity, int group,
                  Band::FieldValues photons, Scalar& stored, Scalar& escaped );

    std::shared_ptr<FlowMesh::LocalGrid> grid;

  private:
    MPI_Comm _comm;
    bool _parallel;
    Geometry _geometry;
    int _owned;
    Medium::Field _medium;
    Band _unknown;
    Flux _conductance, _flux;
    Values _reaction, _rhs, _solution, _inverse, _residual, _z, _direction, _ap;
    std::unique_ptr<linear::Multigrid> _multigrid;
    Kokkos::View<int* [2]> _edge;
    Values _coupling, _anchor;
    DiffusionStencil _stencil;
    std::unique_ptr<linear::DiffusionMultigrid> _rectangular;
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
    std::unique_ptr<linear::ConjugateGradientGraph> _cycle;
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
    void buildFaces( bool heat, Scalar dt );
    void evaluateFlux( const Values& x );
    void solve( Scalar scale, int group );
    void limitHeatFlux( const ConservedField& state, const EOSParams& params,
                        Scalar dt, Scalar scale, const Config& config );
};

//---------------------------------------------------------------------------//
void Diffusion::buildFaces( bool heat, Scalar dt )
{
    _medium.fillGhosts( 1, ConstantProlongation<5>{}, []( int ) {} );
    const auto cells = _geometry;
    const Medium medium{ _medium.view() };
    if ( !heat )
    {
        // The LP closure depends on the full gradient, even for an axial
        // or radial face. Bound the normal derivative at extrema using
        // one-sided differences, then exchange this scalar across blocks.
        Kokkos::parallel_for(
            "photon_gradient", _owned, KOKKOS_LAMBDA( int n ) {
                const Cell c = cells.cell( n );
                Scalar gradient[2];
                for ( int d = 0; d < 2; ++d )
                {
                    Scalar slope = 0;
                    for ( int s = 0; s < 2; ++s )
                    {
                        if ( cells.physical( c.shift( d, s ), d ) )
                            continue;
                        const Cell adj = c.shift( d, 2 * s - 1 );
                        const Scalar diff =
                            Kokkos::abs( medium( c, 0 ) - medium( adj, 0 ) );
                        slope =
                            Kokkos::max( slope, 2 * diff /
                                                    ( medium( c, 3 + d ) +
                                                      medium( adj, 3 + d ) ) );
                    }
                    gradient[d] = slope;
                }
                // Wien-tail energies can be below 1.e-190 J/m^3.
                // Squaring their derivatives directly erases both components.
                medium( c, 2 ) = Kokkos::hypot( gradient[0], gradient[1] );
            } );
        _medium.fillGhosts( 1, ConstantProlongation<5>{}, []( int ) {} );
    }
    const Faces weight( _conductance );
    Kokkos::parallel_for(
        "diffusion_conductance", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell face = c.shift( d, s );
                    if ( cells.physical( face, d ) )
                    {
                        // Adiabatic electron boundary. For photons eliminate
                        // E_wall between F_n=c E_wall/2 and half-cell
                        // diffusion.
                        const Scalar tau =
                            medium( c, 1 ) * cells.width( c.b, d );
                        weight( face, d ) = heat ? 0
                                                 : dt * physics::light_speed /
                                                       ( 2 + 1.5 * tau );
                    }
                    else
                        weight( face, d ) =
                            dt * medium.conductance( face.shift( d, -1 ), face,
                                                     d, heat );
                }
        } );
    _conductance.synchronize();
}

//---------------------------------------------------------------------------//
void Diffusion::evaluateFlux( const Values& x )
{
    const auto cells = _geometry;
    const auto u = _unknown.view();
    Kokkos::parallel_for(
        "diffusion_field", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            u( c.b, c.i, c.j, 0 ) = x( n );
        } );
    _unknown.fillGhosts( 1, ConstantProlongation<1>{}, []( int ) {} );
    const Faces weight( _conductance ), flux( _flux );
    Kokkos::parallel_for(
        "diffusion_flux", _owned, KOKKOS_LAMBDA( int n ) {
            const Cell c = cells.cell( n );
            for ( int d = 0; d < 2; ++d )
                for ( int s = 0; s <= cells.last( c, d ); ++s )
                {
                    const Cell r = c.shift( d, s );
                    const Cell l = r.shift( d, -1 );
                    flux( r, d ) = weight( r, d ) * ( u( l.b, l.i, l.j, 0 ) -
                                                      u( r.b, r.i, r.j, 0 ) );
                }
        } );
    _flux.synchronize();
}

//---------------------------------------------------------------------------//
Scalar Diffusion::refresh()
{
    evaluateFlux( _solution );
    const auto x = _solution, r = _residual, rhs = _rhs, a = _reaction;
    const auto cells = _geometry;
    const Faces flux( _flux );
    const ScaledResidual measure{ _inverse };
    Scalar error;
    Kokkos::parallel_reduce(
        "diffusion_defect", _owned,
        KOKKOS_LAMBDA( int n, Scalar& peak ) {
            r( n ) = ( rhs( n ) - a( n ) * x( n ) ) -
                     flux.integral( cells, cells.cell( n ) );
            const Scalar e = measure( n, r( n ) );
            peak = Kokkos::isfinite( e )
                       ? Kokkos::max( peak, e )
                       : std::numeric_limits<Scalar>::infinity();
        },
        Kokkos::Max<Scalar>( error ) );
    return reduce( _owned ? error : 0, MPI_MAX );
}

//---------------------------------------------------------------------------//
Scalar Diffusion::precondition( bool multigrid )
{
    const auto z = _z, r = _residual, inverse = _inverse;
    if ( multigrid && _rectangular )
        _rectangular->apply( Kokkos::DefaultExecutionSpace{}, r, z );
    else if ( multigrid )
        _multigrid->apply( r, z );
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
    if ( _stencil.neighbor.data() )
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
    const auto cells = _geometry;
    const auto x = _solution, rhs = _rhs, a = _reaction, inverse = _inverse;
    const Faces weight( _conductance );
    const auto edge = _edge;
    const auto coupling = _coupling, anchor = _anchor;
    const auto conductance = _stencil.conductance;
    Kokkos::parallel_for(
        "diffusion_diagonal", _owned, KOKKOS_LAMBDA( int n ) {
            // Normalize each group separately so a small Wien tail cannot
            // underflow the quadratic form or be masked by a brighter group.
            x( n ) /= scale;
            rhs( n ) = a( n ) * x( n );
            const Cell c = cells.cell( n );
            if ( !conductance.data() )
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
                conductance( n, 2 * d ) = lo;
                conductance( n, 2 * d + 1 ) = hi;
                sum += hi + lo;
                if ( edge.data() && edge( n, d ) >= 0 )
                    coupling( edge( n, d ) ) = hi;
                else if ( cells.physical( upper, d ) )
                    diagonal += hi;
                if ( cells.physical( c, d ) )
                    diagonal += lo;
            }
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
    if ( group >= 0 && _rectangular && error <= diffusion_tolerance )
    {
        // Near-constant radiation in vacuum can have a tiny diagonally
        // scaled defect even when the initial guess loses substantial
        // energy through the wall. Test the constant mode of A x = b
        // before taking the zero-iteration exit. Interior faces cancel.
        Scalar input, escape;
        Kokkos::parallel_reduce(
            "radiation_constant_mode", _owned,
            KOKKOS_LAMBDA( int n, Scalar& source, Scalar& loss ) {
                const Cell c = cells.cell( n );
                source += rhs( n );
                for ( int d = 0; d < 2; ++d )
                {
                    if ( cells.physical( c, d ) )
                        loss += conductance( n, 2 * d ) * x( n );
                    if ( cells.physical( c.shift( d, 1 ), d ) )
                        loss += conductance( n, 2 * d + 1 ) * x( n );
                }
            },
            Kokkos::Sum<Scalar>( input ), Kokkos::Sum<Scalar>( escape ) );
        if ( escape > diffusion_tolerance * input )
        {
            // At initialization b_i = a_i x_i. The constant test function
            // gives the following coefficient for the trial space span{x}.
            // Keep b fixed and recheck the original face-flux residual.
            const Scalar weight = input / ( input + escape );
            Kokkos::parallel_for(
                "radiation_initial_guess", _owned,
                KOKKOS_LAMBDA( int n ) { x( n ) *= weight; } );
            error = refresh();
        }
    }
    const bool multigrid = group >= 0 && ( _multigrid || _rectangular ) &&
                           error > diffusion_tolerance;
    if ( multigrid && _rectangular )
        _rectangular->update( conductance, anchor );
    else if ( multigrid )
        _multigrid->update( coupling, anchor );
    const int max_iterations = multigrid ? 8192 : 2048;
    int iterations;
#if defined( KOKKOS_ENABLE_CUDA ) && CUDART_VERSION >= 12040
    if ( multigrid && _cycle )
    {
        auto solve_cycle = [&]( const auto& hierarchy )
        {
            return _cycle->solve(
                hierarchy, _stencil, ScaledResidual{ _inverse }, _solution,
                _residual, _z, _direction, _ap, error, diffusion_tolerance,
                max_iterations, [this]() { return refresh(); } );
        };
        iterations = _rectangular ? solve_cycle( *_rectangular )
                                  : solve_cycle( *_multigrid );
    }
    else
#endif
        iterations = linear::conjugateGradient(
            _owned, _solution, _residual, _z, _direction, _ap,
            diffusion_tolerance, max_iterations, error,
            [this, multigrid]() { return precondition( multigrid ); },
            [this]() { return energy(); }, ScaledResidual{ _inverse },
            [this]( Scalar local ) { return reduce( local, MPI_MAX ); },
            [this]() { return refresh(); } );
    if ( iterations < 0 )
    {
        std::ostringstream message;
        if ( group < 0 )
            message << "Electron conduction";
        else
            message << "Radiation group " << group;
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
void Diffusion::advance( ConservedField& state, const EOSParams& params,
                         Scalar dt, const Config& config,
                         const OpacityTable& opacity, int group,
                         Band::FieldValues photons, Scalar& stored,
                         Scalar& escaped )
{
    using Index = ModelType::ConservedIndex;
    const auto u = state.view();
    const auto cells = _geometry;
    const bool heat = group < 0;
    const Scalar vacuum = config.vacuum_density;
    const Scalar flux_limit = config.flux_limit;
    const Medium medium{ _medium.view() };
    const auto x = _solution, reaction = _reaction;
    const Scalar t_min = EOSType::minimumTemperature( params );
    Scalar local_scale;
    Kokkos::parallel_reduce(
        "diffusion_material", _owned,
        KOKKOS_LAMBDA( int n, Scalar& peak ) {
            const Cell c = cells.cell( n );
            const Scalar rho = u( c.b, c.i, c.j, Index::rho );
            const Scalar active = participation( rho, vacuum );
            if ( !heat && active == 0 )
            {
                // Transparent cells transport the incident radiation without
                // exchanging energy with matter. No EOS or opacity lookup.
                reaction( n ) = cells.volume( c );
                x( n ) = photons( c.b, c.i, c.j, 0 );
                medium( c, 1 ) = 0;
                medium( c, 2 ) = 0;
            }
            else
            {
                const Scalar mx = u( c.b, c.i, c.j, Index::rhou );
                const Scalar my = u( c.b, c.i, c.j, Index::rhou + 1 );
                const Scalar internal = u( c.b, c.i, c.j, Index::E ) -
                                        0.5 * ( mx * mx + my * my ) / rho;
                const Scalar t = EOSType::temperature( rho, internal, params );
                const Scalar capacity =
                    rho * EOSType::heatCapacity( rho, t, params );
                const Scalar available = Kokkos::max(
                    0., internal - rho * EOSType::specificEnergy( rho, t_min,
                                                                  params ) );
                if ( heat )
                {
                    const Scalar z = EOSType::meanCharge( rho, t, params );
                    const auto k = Conductivity::tin( rho, t, z, flux_limit );
                    // Bound the linearized cooling over the whole interval to
                    // the table floor when a latent heat peak raises local C_v.
                    const Scalar cv =
                        t > t_min && available > 0
                            ? Kokkos::min( capacity, available / ( t - t_min ) )
                            : capacity;
                    reaction( n ) = cells.volume( c ) * cv;
                    x( n ) = t;
                    medium( c, 1 ) = active * k.thermal;
                    medium( c, 2 ) = active * k.saturation;
                }
                else
                {
                    // Linearize B_g(T + delta T), then eliminate delta T from
                    // Eqs. (23)-(24). The effective absorption remains
                    // positive.
                    const auto k = opacity.at( group, rho, t );
                    const auto planck = opacity.planck( group, t );
                    const Scalar path =
                        dt * physics::light_speed * rho * active;
                    const Scalar eta =
                        capacity /
                        ( capacity + path * k.emission * planck.derivative );
                    const Scalar absorption = path * k.absorption * eta;
                    const Scalar emission = Kokkos::min(
                        path * k.emission * eta * planck.energy, available );
                    reaction( n ) = cells.volume( c ) * ( 1 + absorption );
                    x( n ) = ( photons( c.b, c.i, c.j, 0 ) + emission ) /
                             ( 1 + absorption );
                    medium( c, 1 ) = active * rho * k.rosseland;
                    medium( c, 2 ) = 0;
                }
            }
            medium( c, 0 ) = x( n );
            medium( c, 3 ) = cells.width( c.b, 0 );
            medium( c, 4 ) = cells.width( c.b, 1 );
            peak = x( n ) >= 0 && Kokkos::isfinite( x( n ) )
                       ? Kokkos::max( peak, x( n ) )
                       : std::numeric_limits<Scalar>::infinity();
        },
        Kokkos::Max<Scalar>( local_scale ) );

    const Scalar scale = reduce( _owned ? local_scale : 0., MPI_MAX );
    if ( !std::isfinite( scale ) )
        throw std::runtime_error( "Invalid energy in the diffusion source" );
    if ( scale == 0 )
        return;
    buildFaces( heat, dt );
    solve( scale, group );
    if ( heat )
        limitHeatFlux( state, params, dt, scale, config );

    // Use the true converged face fluxes, including on block boundaries.
    // The change in material energy is the opposite of the change in group
    // energy plus the net outward radiation flux. This avoids subtracting
    // two very large, nearly equal emission and absorption rates.
    const Faces flux( _flux );
    Scalar local_stored, local_escaped;
    int invalid;
    Kokkos::parallel_reduce(
        "diffusion_energy_balance", _owned,
        KOKKOS_LAMBDA( int n, Scalar& contained, Scalar& lost, int& bad ) {
            const Cell c = cells.cell( n );
            const Scalar volume = cells.volume( c );
            const Scalar rho = u( c.b, c.i, c.j, Index::rho );
            Scalar change = -scale * flux.integral( cells, c ) / volume;
            if ( !heat )
            {
                Scalar& e = photons( c.b, c.i, c.j, 0 );
                const Scalar next = scale * Kokkos::max( 0., x( n ) );
                change += e - next;
                e = next;
                contained += next * volume;
                for ( int d = 0; d < 2; ++d )
                    for ( int s = 0; s < 2; ++s )
                    {
                        const Cell face = c.shift( d, s );
                        if ( cells.physical( face, d ) )
                            lost += ( 2 * s - 1 ) * scale *
                                    cells.area( face, d ) * flux( face, d );
                    }
            }
            if ( participation( rho, vacuum ) > 0 )
            {
                Scalar& total = u( c.b, c.i, c.j, Index::E );
                total += change;
                const Scalar mx = u( c.b, c.i, c.j, Index::rhou );
                const Scalar my = u( c.b, c.i, c.j, Index::rhou + 1 );
                const Scalar internal =
                    total - 0.5 * ( mx * mx + my * my ) / rho;
                if ( !EOSType::inRange( rho, internal, params ) )
                    ++bad;
            }
        },
        Kokkos::Sum<Scalar>( local_stored ),
        Kokkos::Sum<Scalar>( local_escaped ), Kokkos::Sum<int>( invalid ) );
    if ( reduce( invalid, MPI_SUM ) > 0 )
        throw std::runtime_error(
            ( heat ? std::string( "Electron conduction" )
                   : "Radiation group " + std::to_string( group ) ) +
            " moved matter outside the FEOS table" );
    if ( !heat )
    {
        stored += reduce( local_stored, MPI_SUM );
        escaped += reduce( local_escaped, MPI_SUM );
    }
}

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
    }
    _diffusion = std::make_unique<Diffusion>( mesh, _config.cuda_graph );
    if ( initial && _config.enabled )
        _stored_energy =
            _diffusion->equilibrium( state, params, _opacity, _groups );
}

//---------------------------------------------------------------------------//
void Transport::advance( ConservedField& state, const FlowMesh& mesh,
                         const EOSParams& params, Scalar dt )
{
    if ( !( dt > 0 && std::isfinite( dt ) ) || !EOSType::valid( params ) ||
         state.layout()->localGrid() != mesh.localGrid() )
        throw std::invalid_argument( "Invalid FEOS transport state or step" );
    regrid( mesh, state, params );
    _stored_energy = 0;
    // First-order splitting in group order keeps memory linear in N_g
    // and uses the latest matter temperature for each implicit exchange.
    for ( int g = 0; g < static_cast<int>( _groups.size() ); ++g )
        _diffusion->advance( state, params, dt, _config, _opacity, g,
                             _groups[g].view(), _stored_energy,
                             _escaped_energy );
    if ( _config.conduction )
        _diffusion->advance( state, params, dt, _config, _opacity, -1, {},
                             _stored_energy, _escaped_energy );
}

} // namespace radiation
} // namespace heliosk
