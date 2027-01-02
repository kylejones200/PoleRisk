# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.1] - 2026-12-31

### Changed
- The import package is `polerisk`. Release 1.1.0 installed it as `soilmoisture`.
- README examples use functions that exist; the previous ones did not.

### Fixed
- `polerisk.visualization`, `polerisk.ml`, `polerisk.cloud`, `polerisk.pipeline`,
  `polerisk.data_sources` and `polerisk.analysis.analyze_results` can be imported.
  Names they listed but that never existed are gone.
- `MaintenanceScheduler.generate_maintenance_report` works with Polars 1.0 and later.
- pandas is a declared dependency. A `data` extra covers the weather, database,
  pipeline and satellite modules.
- The wheel no longer installs a top-level `tests` package.

### Removed
- `polerisk.data`, which only imported a module that never existed.

### Added
- Initial project structure and core functionality
- Data processing pipeline for soil moisture analysis
- Visualization tools including time series, scatter plots, and site maps
- Interactive HTML dashboard
- Comprehensive documentation

### Changed
- Improved site map visualization with better default location handling
- Enhanced documentation and code comments
- Optimized data loading and processing

### Fixed
- Resolved issues with time zone handling
- Fixed visualization scaling and formatting
- Addressed edge cases in data processing

## [0.1.0] - 2025-08-06
### Added
- Initial public release
- Core functionality for processing and visualizing soil moisture data
- Support for AMSR2 LPRM satellite data and in-situ measurements
