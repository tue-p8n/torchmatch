# `nix run .#<task>` surface for torchmatch.
#
# Python-touching apps default to the cu128 variant venv. Per-variant
# suffixed forms (`test-<variant>`, `lint-<variant>`, `format-<variant>`)
# are emitted for every variant so contributors can pin to a specific
# torch ABI; the `*-cu128` forms are redundant aliases of the unsuffixed
# ones.
#
# Apps run from the repository root (caller's CWD when invoked via
# `nix run .#<app>`). The docyard flake module provides `docs-serve`; it no
# longer ships a build app for a project-owned Nuxt site (explicit mode), so
# `docs-build` is defined here from the same `docyard` options.
{
  pkgs,
  lib,
  variants,
  docyard,
  defaultVariantName ? "cu128",
}:
let
  defaultVariant = variants.${defaultVariantName};

  # Mirrors devshells.nix's hostGpuHook: `nix run` apps don't source the
  # devShell's shellHook, so Triton (transport.samples, benchmarks) falls
  # back to `ldconfig -p` for libcuda.so discovery -- absent on NixOS.
  hostGpuHook = ''
    if [ -d "/run/opengl-driver/lib" ]; then
      export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export TRITON_LIBCUDA_PATH="/run/opengl-driver/lib"
    fi
  '';

  mkVenvApp =
    {
      name,
      variant ? defaultVariant,
      runtimeInputs ? [ ],
      text,
    }:
    pkgs.writeShellApplication {
      inherit name;
      runtimeInputs = [ variant.venv ] ++ runtimeInputs;
      text = ''
        set -euo pipefail
        ${hostGpuHook}
        ${text}
      '';
    };

  mkStdlibPythonApp =
    {
      name,
      text,
    }:
    pkgs.writeShellApplication {
      inherit name;
      runtimeInputs = [ pkgs.python313 ];
      text = ''
        set -euo pipefail
        ${text}
      '';
    };

  toApp = drv: {
    type = "app";
    program = "${drv}/bin/${drv.meta.mainProgram or drv.pname or drv.name}";
  };

  benchmark-init = mkVenvApp {
    name = "benchmark-init";
    text = ''python -m torchmatch.bench init-machine "$@"'';
  };

  benchmark-collect = mkVenvApp {
    name = "benchmark-collect";
    text = ''python -m torchmatch.bench collect "$@"'';
  };

  benchmark-aggregate = mkStdlibPythonApp {
    name = "benchmark-aggregate";
    text = ''python3 scripts/benchmark_aggregate.py "$@"'';
  };

  benchmark-validate = mkStdlibPythonApp {
    name = "benchmark-validate";
    text = ''python3 scripts/benchmark_validate.py benchmarks/results "$@"'';
  };

  perVariantTests = lib.mapAttrs' (
    vname: variant:
    lib.nameValuePair "test-${vname}" (mkVenvApp {
      name = "test-${vname}";
      variant = variant;
      text = ''pytest tests/ "$@"'';
    })
  ) variants;

  perVariantLints = lib.mapAttrs' (
    vname: variant:
    lib.nameValuePair "lint-${vname}" (mkVenvApp {
      name = "lint-${vname}";
      variant = variant;
      text = ''ruff check . "$@"'';
    })
  ) variants;

  test = mkVenvApp {
    name = "test";
    text = ''pytest tests/ "$@"'';
  };

  lint = mkVenvApp {
    name = "lint";
    text = ''ruff check . "$@"'';
  };

  # Execute notebooks and export them as markdown pages for the docs site.
  # Prerequisites: uv sync --group notebooks  (adds matplotlib, jupyter, nbconvert, jupytext)
  nb-render = mkVenvApp {
    name = "nb-render";
    text = ''python scripts/nb_render.py "$@"'';
  };

  # Static build of the explicit-mode Nuxt site into
  # `<site.directory>/.output/public`, for the GitHub Pages workflow. Mirrors
  # the docyard dev-server preamble (preHook, API extraction, bun install),
  # then runs `nuxt generate` with the docyard theme as a layer.
  docs-build =
    let
      site = docyard.site;
      apisJson = builtins.toJSON (
        map (api: {
          inherit (api) language name;
          src = api.src;
        }) site.apis
      );
    in
    pkgs.writeShellApplication {
      name = "docs-build";
      runtimeInputs = [
        docyard.core
        docyard.nodejs
        docyard.bun
        pkgs.jq
        pkgs.coreutils
        (docyard.python.withPackages (ps: [ ps.griffe ]))
      ];
      text = ''
        REPO_ROOT="$PWD"
        export DOCYARD_SEARCH_BACKEND=${lib.escapeShellArg site.search.backend}
        export DOCYARD_RENDER_MODE=${lib.escapeShellArg site.render.mode}
        export DOCYARD_RENDER_TARGET=${lib.escapeShellArg site.render.target}
        export DOCYARD_CONTENT_RUNTIME=${lib.escapeShellArg site.render.contentRuntime}
        ${lib.concatStrings (
          lib.mapAttrsToList (k: v: "export ${k}=${lib.escapeShellArg v}\n") site.extraEnv
        )}
        ${site.preHook}
        SITE_DIR="$REPO_ROOT/${site.directory}"
        tmpdir=$(mktemp -d)
        trap 'rm -rf "$tmpdir"' EXIT
        jq -n \
          --arg out "$SITE_DIR/${site.outDir}" \
          --arg root "$REPO_ROOT" \
          --argjson apis ${lib.escapeShellArg apisJson} \
          '{out: $out, apis: ($apis | map(.src = ($root + "/" + .src))), packages: []}' \
          > "$tmpdir/docyard.config.json"
        DOCYARD_THEME_PATH=${lib.escapeShellArg docyard.themePath} \
          docyard extract all --config "$tmpdir/docyard.config.json"
        cd "$SITE_DIR"
        # A DOCYARD_THEME_PATH inherited from a devshell would make the
        # install-time `nuxt prepare` load the theme before NODE_PATH is set.
        env -u DOCYARD_THEME_PATH bun install --frozen-lockfile
        export NODE_PATH="$SITE_DIR/node_modules''${NODE_PATH:+:$NODE_PATH}"
        DOCYARD_THEME_PATH=${lib.escapeShellArg docyard.themePath} bun run build
      '';
    };

  flatApps = {
    inherit
      benchmark-init
      benchmark-collect
      benchmark-aggregate
      benchmark-validate
      ;
    inherit test lint;
    inherit nb-render docs-build;
  }
  // perVariantTests
  // perVariantLints;
in
lib.mapAttrs (_n: drv: toApp drv) flatApps
