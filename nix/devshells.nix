# Per-variant dev shells for torchmatch, built using tue-p8n/nix.
#
# The shell exposes the uv2nix-built variant venv on PATH (so `python -c
# "import torchmatch"` works without `uv sync`), and additionally keeps
# `uv` available so contributors can `uv sync --extra <variant>` for
# editable iteration on torchmatch itself.
{
  pkgs,
  tue-p8n,
  variants,
  defaultVariantName ? "cu128",
}:
let
  p8n = tue-p8n.lib pkgs;

  mkShellFor =
    {
      name,
      variant,
      accelerator,
    }:
    p8n.uv.mkShell {
      name = "torchmatch-${name}";
      inherit accelerator;
      packages = [
        variant.venv
        pkgs.clang-tools
        pkgs.cmake
        pkgs.just
        pkgs.openssl
        pkgs.ruff
        pkgs.pyright
        pkgs.bun
        pkgs.nodejs_24
      ];
      shellHook = ''
        export TORCH_EXTENSIONS_DIR="$VIRTUAL_ENV/torch_extensions"
        echo " >>> torchmatch ${name} shell (uv $(uv --version 2>/dev/null | head -n1))"
      '';
    };

  shells = {
    cpu = mkShellFor {
      name = "cpu";
      variant = variants.cpu;
      accelerator = "cpu";
    };
    cu126 = mkShellFor {
      name = "cu126";
      variant = variants.cu126;
      accelerator = "cuda12_6";
    };
    cu128 = mkShellFor {
      name = "cu128";
      variant = variants.cu128;
      accelerator = "cuda12_8";
    };
    cu130 = mkShellFor {
      name = "cu130";
      variant = variants.cu130;
      accelerator = "cuda13_0";
    };
    cu132 = mkShellFor {
      name = "cu132";
      variant = variants.cu132;
      accelerator = "cuda13_2";
    };
    cu134 = mkShellFor {
      name = "cu134";
      variant = variants.cu134;
      accelerator = "cuda13_4";
    };
  };
in
shells // { default = shells.${defaultVariantName}; }
