"""Make the test image and the reference renders for the Rust parity tests.

Usage: python scripts/parity/make_reference.py <spektrafilm-repository>

The script writes to `tests/reference/`. All `.f32` files contain
little-endian 32-bit floats: height x width x RGB, with no header.
"""

import argparse
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

REFERENCE_COMMIT = "3bb2c2d2801ff68b92019cf1dbcbb133d60832bc"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "tests" / "reference"

SEED = 20261223
WIDTH, HEIGHT = 64, 48
MID_GRAY = 0.18
RAMP_ROWS = 4
RAMP_STOPS = (-10.0, 6.0)
# Half of the random colors are uniform in [0, 1). The other half have a random
# exposure in each channel, which gives dark and very saturated colors.
UNIFORM_ROWS = 22
RANDOM_STOPS = (-8.0, 4.0)

# File name suffix and name in the Python project for each output color space.
OUTPUT_SPACES = {
    "srgb": "sRGB",
    "display_p3": "Display P3",
    "adobe_rgb": "Adobe RGB (1998)",
}


def check_repository(repository: Path) -> None:
    """Stop if the repository is not a clean copy of the reference commit."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(repository), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "HEAD")
    if commit != REFERENCE_COMMIT:
        sys.exit(f"wrong commit: expected {REFERENCE_COMMIT}, found {commit}")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("the Python repository has local changes")


def make_test_image() -> np.ndarray:
    """Make a gray ramp that starts with black, then random colors."""
    random = np.random.default_rng(SEED)
    ramp = MID_GRAY * 2.0 ** np.linspace(*RAMP_STOPS, RAMP_ROWS * WIDTH)
    ramp[0] = 0.0
    uniform = random.random((UNIFORM_ROWS * WIDTH, 3))
    exposed_count = HEIGHT * WIDTH - len(ramp) - len(uniform)
    exposed = MID_GRAY * 2.0 ** random.uniform(*RANDOM_STOPS, (exposed_count, 3))
    pixels = np.concatenate([np.repeat(ramp[:, None], 3, axis=1), uniform, exposed])
    return pixels.reshape(HEIGHT, WIDTH, 3).astype("<f4")


def render(image: np.ndarray, film: str, output_space: str) -> np.ndarray:
    """Render one film with the settings of `crates/spektrafilm-core/tests/parity.rs`."""
    from spektrafilm import init_params, simulate
    from spektrafilm.profiles.io import load_profile

    target_print = load_profile(film).info.target_print
    params = init_params(film, target_print or film)
    params.io.scan_film = target_print is None
    params.io.input_color_space = "sRGB"
    params.io.input_cctf_decoding = False
    params.io.output_color_space = output_space
    params.io.output_cctf_encoding = False
    params.camera.auto_exposure = False
    params.camera.lens_blur_um = 0.0
    params.enlarger.lens_blur = 0.0
    params.scanner.lens_blur = 0.0
    params.scanner.unsharp_mask = (0.0, 0.0)
    params.film_render.grain.active = False
    params.film_render.halation.active = False
    params.film_render.glare.active = False
    params.print_render.glare.active = False
    # A size of 0 also disables the exponential tail of the coupler blur.
    params.film_render.dir_couplers.diffusion_size_um = 0.0
    return simulate(image, params)


def color_films(repository: Path) -> list[str]:
    """List the color films, without the print materials."""
    from spektrafilm.profiles.io import load_profile

    profiles = repository / "src" / "spektrafilm" / "data" / "profiles"
    films = []
    for path in sorted(profiles.glob("*.json")):
        info = load_profile(path.stem).info
        if info.stage == "filming" and info.channel_model == "color":
            films.append(path.stem)
    return films


def write_provenance() -> None:
    """Write the information that is necessary to make the same files again."""
    packages = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()})
    lines = [
        "Reference renders of the Python project https://github.com/andreavolpato/spektrafilm",
        "",
        f"Commit: {REFERENCE_COMMIT}",
        f"Python: {platform.python_version()}",
        f"Platform: {platform.system()} {platform.machine()}",
        f"Seed: {SEED}",
        "Command: python scripts/parity/make_reference.py <spektrafilm-repository>",
        f"Format: little-endian f32, {HEIGHT} rows x {WIDTH} columns x RGB, no header",
        "",
        "Packages:",
        *packages,
    ]
    (OUTPUT_DIR / "reference.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="path of the Python spektrafilm repository")
    repository = parser.parse_args().repository.resolve()
    check_repository(repository)
    # Always import the checked repository, not a different installed copy.
    sys.path.insert(0, str(repository / "src"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image = make_test_image()
    image.tofile(OUTPUT_DIR / "input.f32")
    films = color_films(repository)
    for film in films:
        for suffix, output_space in OUTPUT_SPACES.items():
            output = render(image, film, output_space)
            if output.shape != image.shape or not np.isfinite(output).all():
                sys.exit(f"invalid output for {film} in {output_space}")
            output.astype("<f4").tofile(OUTPUT_DIR / f"{film}.{suffix}.f32")
            print(f"{film} {output_space}: {output.min():.6f} to {output.max():.6f}")
    write_provenance()
    print(f"wrote {len(films)} films to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
