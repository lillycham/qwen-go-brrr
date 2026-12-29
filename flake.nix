{
  description = "qwen-go-brrr: hyper-optimised Qwen3.5 Metal inference engine for Apple Silicon (M1 8GB / M4 16GB)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "aarch64-darwin";
      pkgs = import nixpkgs {
        inherit system;
      };
    in
    {
      devShells.${system}.default = pkgs.mkShellNoCC {
        name = "qwen-go-brrr-dev";

        packages = with pkgs; [
          cmake
          ninja
          pkg-config
          git
          jq
          ripgrep
          uv
          curl
          python312
        ];

        shellHook = ''
          if [ -d "/Volumes/Storage/hf" ]; then
            export HF_HOME="/Volumes/Storage/hf"
          else
            export HF_HOME="$PWD/.cache/hf"
          fi
          export UV_CACHE_DIR="$PWD/.cache/uv"
          export CMAKE_C_COMPILER="/usr/bin/clang"
          export CMAKE_CXX_COMPILER="/usr/bin/clang++"
          export CMAKE_OBJCXX_COMPILER="/usr/bin/clang++"
          export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
        '';
      };
    };
}
