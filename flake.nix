{
  description = "Linear assignment and optimal transport solvers for PyTorch";

  inputs = {
    tue-p8n.url = "github:tue-p8n/nix";
    nixpkgs.follows = "tue-p8n/nixpkgs";
    flake-parts.follows = "tue-p8n/flake-parts";
    nixpkgs-cuda.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    inputs@{
      flake-parts,
      tue-p8n,
      ...
    }:
    let
      selectCudaVariant =
        lib: pkgs: variants: context:
        let
          v = pkgs.cudaPackages.cudaMajorMinorVersion or null;
        in
        if v == null then
          throw "${context}: pkgs.cudaPackages has no cudaMajorMinorVersion"
        else if lib.hasPrefix "13.4" v then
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
          throw "${context}: no wheel for CUDA ${v}. Supported: 12.6, 12.8, 13.x";
    in
    flake-parts.lib.mkFlake { inherit inputs; } {
      imports = [
        tue-p8n.flakeModules.cuda
        tue-p8n.flakeModules.formatting
      ];
      systems = [ "x86_64-linux" ];

      perSystem =
        {
          system,
          pkgs,
          lib,
          ...
        }:
        let
          variants = import ./nix/variants.nix {
            inherit pkgs lib tue-p8n;
            workspaceRoot = ./.;
          };
        in
        {
          p8n.cuda.overlays = [
            (_final: _prev: {
              cudaPackages_13_4 =
                (import inputs.nixpkgs-cuda {
                  inherit system;
                  config.allowUnfree = true;
                }).cudaPackages_13_4;
            })
          ];

          devShells = import ./nix/devshells.nix {
            inherit pkgs tue-p8n variants;
            defaultVariantName = "cu128";
          };

          packages = {
            torchmatch = variants.cpu.package;
            torchmatchWithCuda = (selectCudaVariant lib pkgs variants "torchmatchWithCuda").package;
          };

          treefmt = {
            programs = {
              # clang-tidy lacks a compilation database for torch/CUDA headers here.
              clang-tidy.enable = false;
              prettier.enable = true;
            };
            settings = {
              global.excludes = [ "docs/**" ];
              formatter.clang-format = {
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
                  "*.cu"
                  "*.cuh"
                ];
              };
            };
          };
        };

      flake.overlays.default =
        final: _prev:
        let
          lib = final.lib;
          variants = import ./nix/variants.nix {
            pkgs = final;
            inherit lib tue-p8n;
            workspaceRoot = ./.;
          };
        in
        {
          torchmatch = variants.cpu.package;
          torchmatchWithCuda = (selectCudaVariant lib final variants "torchmatch overlay").package;
        };
    };
}
