# Contributing to `perpetual`

## Development Setup

The repository comes with a predefined set of development tools in the `Makefile` which can be listed by running `make help` or `make`. Before you start contributing or developing further it is required that you initialize the artifacts and dependencies needed for conducting the unit-tests. To do this run the following command:

```sh
make init
```

For development, it is assumed you have a recent stable Rust toolchain (see `rust-toolchain.toml`), Python 3.11 or newer, and [`uv`](https://docs.astral.sh/uv/) installed.

### Running tests

To run the tests in the repository use `make test` - this will run all tests available in the repository. For Python or Rust specific tests that have no downstream or upstream impact use `make py-test` or `make rust-test`, respectively.

Before opening a pull request also run `make fmt` and `make lint` to format and lint the Rust code. The Python code is formatted and linted with [`ruff`](https://docs.astral.sh/ruff/), which `make py-test` and the pre-commit hooks run for you.

### R package

The R package in `package-r` builds against a vendored copy of the core Rust crate. Run `make vendor-r` to refresh that copy after changing anything in `src/`, and `make gen-r-docs` to regenerate the R documentation. The R tests are run with `scripts/run-r-tests.sh` (or `scripts/run-r-tests.ps1` on Windows).

## Benchmarking

Benchmarking is run using the [`criterion`](https://github.com/bheisler/criterion.rs) Rust crate.
To run the benchmarks, you can run the following command from your terminal.

```sh
cargo bench
```

specific benchmarks can be targeted by referring to them by name.

```sh
cargo bench training_benchmark_cal_housing
```

## Pre-commit

The [`pre-commit`](https://pre-commit.com/) framework should be installed and used to ensure all commits meet the required formatting, and linting checks prior to a commit being made to the repository. This is installed by `make init` too.

## Serialization

The saving and loading of the model is all handled by the [`serde`](https://docs.rs/serde/latest/serde/) and [`serde_json`](https://docs.rs/serde_json/latest/serde_json/) crates.

Because of this you will see the following attribute calls sprinkled throughout the package.

```rust
#[derive(Deserialize, Serialize)]
```

Additionally in order to not break backwards compatibility with models saved in previous versions, any new items added to the `Tree` or `PerpetualBooster` structs should have a default value defined. This way models can be loaded, even if they were saved before the new field was added.
A default value can be added to a field using the `#[serde(default = "default_sample_method")]` attribute, where the string that default is referring to must be the name of a valid function. The following is a complete example of this.

```rust
use crate::sampler::{SampleMethod, Sampler};

#[derive(Deserialize, Serialize)]
pub struct PerpetualBooster {
    // ...
    #[serde(default = "default_sample_method")]
    pub sample_method: SampleMethod,
    // ...
}

fn default_sample_method() -> SampleMethod {
    SampleMethod::None
}
```
