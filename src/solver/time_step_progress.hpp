//---------------------------------------------------------------------------//
/*!
  \file time_step_progress.hpp
  \brief MPI-rank-0 terminal progress display powered by indicators.

  Tracks time-marching progress against both physical time and step limits on
  MPI rank 0, throttling redraws to minimize I/O overhead during fast loops
  and restoring console state cleanly on completion or early exit.
*/
#ifndef HELIOSK_SOLVER_TIME_STEP_PROGRESS_HPP
#define HELIOSK_SOLVER_TIME_STEP_PROGRESS_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>

#include <indicators/cursor_control.hpp>
#include <indicators/progress_bar.hpp>
#include <unistd.h>

#include "math/precision.hpp"

namespace heliosk
{
namespace solver
{
class TimeStepProgress
{
  public:
    TimeStepProgress( const int comm_rank, const Scalar t_start,
                      const Scalar t_end, const int step_start,
                      const int max_steps )
        : _t_start( t_start )
        , _t_end( t_end )
        , _step_start( step_start )
        , _max_steps( max_steps )
        , _active( ( comm_rank == 0 ) &&
                   ( t_end > t_start || max_steps > step_start ) )
        , _is_tty( ::isatty( STDOUT_FILENO ) != 0 )
    {
        if ( !_active )
            return;

        if ( _is_tty )
            indicators::show_console_cursor( false );

        _bar = std::make_unique<indicators::ProgressBar>(
            indicators::option::BarWidth{ std::size_t{ 40 } },
            indicators::option::Start{ "[" }, indicators::option::Fill{ "=" },
            indicators::option::Lead{ ">" },
            indicators::option::Remainder{ " " },
            indicators::option::End{ "]" },
            indicators::option::ShowPercentage{ true },
            indicators::option::ShowElapsedTime{ true },
            indicators::option::ShowRemainingTime{ true },
            indicators::option::ForegroundColor{
                _is_tty ? indicators::Color::cyan
                        : indicators::Color::unspecified },
            indicators::option::MaxProgress{ std::size_t{ 100 } } );
        _last_draw_time = std::chrono::steady_clock::now();
    }

    TimeStepProgress( const TimeStepProgress& ) = delete;
    TimeStepProgress& operator=( const TimeStepProgress& ) = delete;

    ~TimeStepProgress()
    {
        if ( !_active || _finished )
            return;

        if ( _drawn )
        {
            std::fputc( '\n', stdout );
            std::fflush( stdout );
        }
        if ( _is_tty )
            indicators::show_console_cursor( true );
    }

    //-----------------------------------------------------------------------//
    //! Update progress bar with throttled terminal redraws.
    void update( const int step, const Scalar time, const Scalar dt,
                 const int num_blocks )
    {
        if ( !_active || _finished )
            return;

        const double t_frac =
            ( _t_end > _t_start )
                ? std::clamp( static_cast<double>( time - _t_start ) /
                                  static_cast<double>( _t_end - _t_start ),
                              0.0, 1.0 )
                : 0.0;
        const double s_frac =
            ( _max_steps > _step_start )
                ? std::clamp(
                      static_cast<double>( step - _step_start ) /
                          static_cast<double>( _max_steps - _step_start ),
                      0.0, 1.0 )
                : 0.0;
        const double frac = std::max( t_frac, s_frac );
        const std::size_t pct = std::min<std::size_t>(
            static_cast<std::size_t>( std::clamp( frac, 0.0, 1.0 ) * 100.0 ),
            std::size_t{ 99 } );

        const auto now = std::chrono::steady_clock::now();
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                now - _last_draw_time )
                .count();
        if ( _drawn && pct <= _last_pct && elapsed_ms < 50 )
            return;

        _last_draw_time = now;
        _last_pct = pct;
        _drawn = true;

        _bar->set_option( indicators::option::PostfixText{
            formatPostfix( step, time, dt, num_blocks ) } );
        _bar->set_progress( pct );
    }

    //-----------------------------------------------------------------------//
    //! Render final 100% progress line and restore console cursor.
    void finish( const int step, const Scalar time, const Scalar dt,
                 const int num_blocks )
    {
        if ( !_active || _finished )
            return;

        _bar->set_option( indicators::option::PostfixText{
            formatPostfix( step, time, dt, num_blocks ) } );
        _bar->set_progress( std::size_t{ 100 } );

        if ( _is_tty )
        {
            indicators::show_console_cursor( true );
            std::fflush( stdout );
        }
        _drawn = true;
        _finished = true;
    }

  private:
    std::string formatPostfix( const int step, const Scalar time,
                               const Scalar dt, const int num_blocks )
    {
        std::ostringstream oss;
        oss << "step=" << step << " | t=";
        // SI laser pulses can be femto-/picoseconds; fixed four-decimal
        // formatting would misleadingly display both time and end time as 0.
        if ( _t_end > 0.0 && std::abs( _t_end ) < 1.0e-3 )
            oss << std::scientific << std::setprecision( 3 );
        else
            oss << std::fixed << std::setprecision( 4 );
        oss << time;
        if ( _t_end > _t_start )
            oss << "/" << _t_end;
        oss << " | dt=" << std::scientific << std::setprecision( 2 ) << dt
            << " | blocks=" << num_blocks;

        std::string text = oss.str();
        if ( text.size() > _max_postfix_len )
            _max_postfix_len = text.size();
        else
            text.append( _max_postfix_len - text.size(), ' ' );
        return text;
    }

    Scalar _t_start = Scalar( 0 );
    Scalar _t_end = Scalar( 0 );
    int _step_start = 0;
    int _max_steps = 0;
    bool _active = false;
    bool _is_tty = false;
    bool _drawn = false;
    bool _finished = false;
    std::size_t _last_pct = 0;
    std::size_t _max_postfix_len = 0;
    std::chrono::steady_clock::time_point _last_draw_time{};
    std::unique_ptr<indicators::ProgressBar> _bar;
};

} // namespace solver
} // namespace heliosk

#endif // end HELIOSK_SOLVER_TIME_STEP_PROGRESS_HPP
