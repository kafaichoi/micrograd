{
  description = "micrograd learning environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            (pkgs.python3.withPackages (ps: [
              ps.numpy
              ps.matplotlib
              ps.scikit-learn
              ps.graphviz
              ps.jupyterlab
              ps.pytest
              ps.pyarrow
              ps.torch
            ]))
            pkgs.graphviz
          ];
          shellHook = ''
            echo "micrograd env: $(python --version), from repo root: import micrograd works"
            echo "notebooks: jupyter lab demo.ipynb"
          '';
        };
      });
    };
}
