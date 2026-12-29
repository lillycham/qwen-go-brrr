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
      devShells.${system}.default = pkgs.mkShell {
        name = "qwen-go-brrr-dev";

        packages = with pkgs; [
          apple-sdk_15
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
          export SDKROOT="${pkgs.apple-sdk_15}/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
          if [ -d "/Volumes/Storage/hf" ]; then
            export HF_HOME="/Volumes/Storage/hf"
          else
            export HF_HOME="$PWD/.cache/hf"
          fi
          export UV_CACHE_DIR="$PWD/.cache/uv"
        '';
      };
    };
}
