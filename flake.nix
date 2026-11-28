{
  description = "Linear assignment problem solvers for PyTorch";

  inputs = {
    tue-p8n.url = "github:tue-p8n/nix";
    nixpkgs.follows = "tue-p8n/nixpkgs";
    flake-parts.url = "github:hercules-ci/flake-parts";

    # Formatter
    treefmt.follows = "tue-p8n/treefmt";

    # Pre-commit
    git-hooks.follows = "tue-p8n/git-hooks";

    # Documentation framework
    docyard = {
      url = "github:docyard-project/docyard";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    nixpkgs-cuda.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    inputs@{
      flake-parts,
      tue-p8n,
      ...
    }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      imports = [
        inputs.git-hooks.flakeModule
        inputs.treefmt.flakeModule
        inputs.docyard.flakeModules.default
      ];
      systems = [ "x86_64-linux" ];

      perSystem =
        {
          config,
          system,
          pkgs,
          lib,
          ...
        }:
        let
          variants = import ./nix/variants.nix {
            inherit
              pkgs
              lib
              tue-p8n
              ;
            workspaceRoot = ./.;
          };

          apps = import ./nix/apps.nix {
            inherit pkgs lib variants;
            inherit (config) docyard;
            defaultVariantName = "cu128";
          };

          devShells = import ./nix/devshells.nix {
            inherit
              pkgs
              lib
              tue-p8n
              variants
              ;
            docyardCore = config.docyard.core;
            docyardThemePath = config.docyard.themePath;
            defaultVariantName = "cu128";
          };
          # Select the named variant matching the active pkgs.cudaPackages version.
          # Users choose the CUDA version by passing a different pkgs scope
          # (e.g. pkgs.cudaPackages_13_0.pkgs) rather than by picking a suffixed name.
          cudaVariant =
            let
              v = pkgs.cudaPackages.cudaMajorMinorVersion;
            in
            if lib.hasPrefix "13.4" v then
              variants.cu134
            else if lib.hasPrefix "13.2" v then
              variants.cu132
            else if lib.hasPrefix "13." v then
              variants.cu130
            else if v == "12.6" then
              variants.cu126
            else if lib.hasPrefix "12." v then
              variants.cu128
            else
              throw "torchmatchWithCuda: no wheel for CUDA ${v}. Supported: 12.6, 12.8, 13.x";
        in
        {
          _module.args.pkgs =
            let
              nixpkgsCuda = import inputs.nixpkgs-cuda {
                inherit system;
                config.allowUnfree = true;
              };
            in
            import inputs.nixpkgs {
              inherit system;
              config = {
                allowUnfree = true;
                cudaSupport = true;
                cudaForwardCompat = true;
              };
              overlays = [
                (_final: _prev: {
                  cudaPackages_13_4 = nixpkgsCuda.cudaPackages_13_4;
                })
              ];
            };

          inherit apps devShells;

          docyard = {
            enable = true;
            site = {
              directory = "docs/site";
              apis = [
                {
                  language = "python";
                  name = "torchmatch";
                  src = "sources";
                }
              ];
              outDir = "public/docyard";
              preHook = "python3 scripts/benchmark_aggregate.py";
              extraEnv = {
                NODE_OPTIONS = "--max-old-space-size=4096";
              };
            };
          };

          packages = {
            # Default (disabled for now)
            # default = ...;

            # CPU — no compiled CUDA extension; always available
            torchmatch = variants.cpu.package;

            # CUDA — version follows pkgs.cudaPackages (override pkgs to change it)
            torchmatchWithCuda = cudaVariant.package;

            # OCI image for running the benchmark suite via Apptainer/Docker on
            # hosts where Nix is undesirable (e.g. HPC).
            # `nix build .#benchmark-image` streams a `docker load`-compatible tar to
            # stdout; see nix/benchmark-image.nix and .github/workflows/benchmark-image.yml.
            benchmark-image = import ./nix/benchmark-image.nix {
              inherit pkgs;
              variant = variants.cu128;
            };
          };

          # Git Hooks.
          # https://github.com/cachix/git-hooks.nix/blob/master/flake-module.nix
          pre-commit.settings = {
            package = pkgs.prek;
            hooks = {
              # Treefmt (see above)
              treefmt = {
                enable = true;
                package = config.treefmt.build.wrapper;
              };

              # File hygiene.
              check-toml.enable = true;
              check-yaml.enable = true;
              check-json.enable = true;
              check-merge-conflicts.enable = true;
              check-added-large-files.enable = true;
              end-of-file-fixer = {
                enable = true;

                # Generated by docyard's API extraction; not hand-edited.
                excludes = [ "docs/site/public/docyard/.*" ];
              };
              trim-trailing-whitespace = {
                enable = true;

                # Preserve markdown "two trailing spaces = line break" semantics.
                args = [ "--markdown-linebreak-ext=md" ];
              };
            };
          };

          # Treefmt
          # https://github.com/numtide/treefmt-nix
          treefmt = {
            programs = {
              deadnix.enable = true;
              shellcheck.enable = true;
              shfmt.enable = true;
              clang-format.enable = true;
              # clang-tidy needs a compilation database (torch/CUDA/stdlib
              # include paths) it doesn't have here, so it fails to find even
              # <algorithm>/<cstdint> on every file. Disabled until that's
              # wired up; re-enabling without it just blocks CI on noise.
              clang-tidy.enable = false;
              prettier.enable = true;
              ruff.check = true;
              ruff.format = true;
            };
            settings = {
              global.excludes = [
                "docs/site/content/**"
                # Generated by docyard's API extraction; its JSON formatting
                # doesn't match prettier's and shouldn't -- it's not hand-edited.
                "docs/site/public/docyard/**"
                # Raw pytest-benchmark JSON, written verbatim by
                # `torchmatch.bench collect`. Reformatting these is pointless
                # churn on machine output, and results PRs should touch only
                # what the tool wrote.
                "benchmarks/results/**"
                # Generated by scripts/build_pypi_index.py: deterministic PEP
                # 503 index pages, not hand-edited. Reformatting would only
                # drift again on the next release-workflow run.
                "docs/simple/**"
              ];
              formatter = {
                shellcheck.options = [
                  "-s"
                  "bash"
                ];
                ruff-check.priority = 1;
                ruff-check.options = [ "--fix-only" ];
                ruff-format.priority = 2;
                clang-format = {
                  args = [
                    "-i"
                    "--style=${./.clang-format}"
                  ];
                  includes = [
                    "*.c"
                    "*.cc"
                    "*.cpp"
                    "*.h"
                    "*.hh"
                    "*.hpp"
                    "*.glsl"
                    "*.cu"
                    "*.cuh"
                  ];
                };
              };
            };
          };
        };

      # Overlay — lets consumers do:
      #   pkgs.extend inputs.torchmatch.overlays.default
      # or, to pin a specific CUDA version:
      #   pkgs.cudaPackages_13_0.pkgs.extend inputs.torchmatch.overlays.default
      # The CUDA variant is selected by reading final.cudaPackages.cudaMajorMinorVersion,
      # so overriding pkgs.cudaPackages is all that is needed to change the CUDA version.
      flake.overlays.default =
        final: _prev:
        let
          lib = final.lib;
          variantsFromFinal = import ./nix/variants.nix {
            pkgs = final;
            inherit lib;
            inherit (inputs) tue-p8n;
            workspaceRoot = ./.;
          };
          cudaVersion = final.cudaPackages.cudaMajorMinorVersion or null;
          cudaVariant =
            if cudaVersion == null then
              throw "torchmatch overlay: pkgs.cudaPackages has no cudaMajorMinorVersion"
            else if lib.hasPrefix "13.4" cudaVersion then
              variantsFromFinal.cu134
            else if lib.hasPrefix "13.2" cudaVersion then
              variantsFromFinal.cu132
            else if lib.hasPrefix "13." cudaVersion then
              variantsFromFinal.cu130
            else if cudaVersion == "12.6" then
              variantsFromFinal.cu126
            else if lib.hasPrefix "12." cudaVersion then
              variantsFromFinal.cu128
            else
              throw "torchmatch overlay: no wheel for CUDA ${cudaVersion}. Supported: 12.6, 12.8, 13.x";
        in
        {
          torchmatch = variantsFromFinal.cpu.package;
          torchmatchWithCuda = cudaVariant.package;
        };
    };
}
