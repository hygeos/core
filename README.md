# Core
Common Operations for Robust Engineering

> **Note: this package has been renamed to `hygeos-core`.**
>
> The rename (done on the `new` branch, commit `ef7236d`) affects:
>
> - **Distribution name**: `core` → `hygeos-core` (`pip install hygeos-core`)
> - **Import name**: `import core` / `from core import ...` → `import hygeos_core` / `from hygeos_core import ...` (the module directory `core/` became `hygeos_core/`). This is a breaking change for all downstream packages.
> - **Repository**: `github.com/hygeos/core` → `github.com/hygeos/hygeos-core`
>
> This branch (`main`) still contains the old `core` package; use `hygeos-core` from the renamed repository for new work.

A collection of common procedures for generic programming purposes

## Installation

To install or update this module from github in your current python environment, use the following command:

    pip install --no-cache-dir git+https://github.com/hygeos/core.git

To install it from a cloned folder, in editable mode:

    pip install -e <dir/to/core/>
