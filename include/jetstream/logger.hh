#ifndef JETSTREAM_LOGGER_HH
#define JETSTREAM_LOGGER_HH

#include <ostream>
#include <string>
#include <mutex>
#include <vector>

#ifndef JST_FMT_INCLUDED
#define JST_FMT_INCLUDED

#if !defined(JST_FMT_HEADER_ONLY) && !defined(JST_FMT_COMPILED)
#define JST_FMT_HEADER_ONLY
#endif
#include <jetstream/fmt/format.h>
#include <jetstream/fmt/color.h>
#include <jetstream/fmt/ostream.h>
#include <jetstream/fmt/ranges.h>

#endif  // JST_FMT_INCLUDED

#include "jetstream/config.hh"
#include "jetstream/macros.hh"

JETSTREAM_API std::string& JST_LOG_LAST_WARNING();
JETSTREAM_API std::string& JST_LOG_LAST_ERROR();
JETSTREAM_API std::string& JST_LOG_LAST_FATAL();
JETSTREAM_API std::vector<std::string> JST_LOG_RECENT();

JETSTREAM_API void JST_LOG_SET_DEBUG_LEVEL(int level);

#ifdef JST_DEBUG_MODE
#define JST_LOG_DEBUG_DEFAULT_LEVEL 3
#else
#define JST_LOG_DEBUG_DEFAULT_LEVEL 2
#endif

JETSTREAM_API std::mutex& _JST_LOG_MUTEX();
JETSTREAM_API int& _JST_LOG_DEBUG_LEVEL();
JETSTREAM_API std::ostream& JST_LOG_SINK();
JETSTREAM_API std::ostream& _JST_LOG_STREAM();
JETSTREAM_API void JST_LOG_SET_SINK(std::ostream*);
JETSTREAM_API void JST_LOG_RESTORE_STDOUT();
JETSTREAM_API void JST_LOG_COLOR(bool);
JETSTREAM_API jst::fmt::text_style JST_LOG_STYLE(const jst::fmt::text_style&);

namespace Jetstream::Logging {

enum class Level { Trace, Debug, Info, Warn, Error, Fatal };

JETSTREAM_API void Write(Level level, jst::fmt::string_view format, jst::fmt::format_args args);
JETSTREAM_API std::string LastWarning();
JETSTREAM_API std::string LastError();
JETSTREAM_API std::string LastFatal();

template<typename... Args>
void WriteChecked(Level level, jst::fmt::format_string<Args...> format, Args&&... args) {
    Write(level, format, jst::fmt::make_format_args(args...));
}

}  // namespace Jetstream::Logging

#define _JST_LOG_WRITE(minimum, level, ...) if (_JST_LOG_DEBUG_LEVEL() >= (minimum)) { \
    ::Jetstream::Logging::WriteChecked(::Jetstream::Logging::Level::level, __VA_ARGS__); \
}

#ifndef JST_TRACE
#ifdef JST_DEBUG_MODE
#define JST_TRACE(...) _JST_LOG_WRITE(4, Trace, __VA_ARGS__)
#else
#define JST_TRACE(...)
#endif
#endif

#ifndef JST_DEBUG
#define JST_DEBUG(...) _JST_LOG_WRITE(3, Debug, __VA_ARGS__)
#else
#define JST_DEBUG(...)
#endif

#ifndef JST_INFO
#define JST_INFO(...) _JST_LOG_WRITE(2, Info, __VA_ARGS__)
#else
#define JST_INFO(...)
#endif

#ifndef JST_WARN
#define JST_WARN(...) _JST_LOG_WRITE(1, Warn, __VA_ARGS__)
#else
#define JST_WARN(...)
#endif

#ifndef JST_ERROR
#define JST_ERROR(...) _JST_LOG_WRITE(0, Error, __VA_ARGS__)
#else
#define JST_ERROR(...)
#endif

#ifndef JST_FATAL
#define JST_FATAL(...) _JST_LOG_WRITE(0, Fatal, __VA_ARGS__)
#else
#define JST_FATAL(...)
#endif

#endif
