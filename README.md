# Fixed-mask metric chart refinement

This is a standalone geometry-processing source package. It does not redistribute scans,
meshes, trained weights, annotation data, or CT renders. The geometry-derived illustration in `docs/` is separate from the source-code license.

## What this does

Most TIFXYZ grids already have a usable flattened coordinate system. Some
have moderate local physical stretching; others contain disconnected
components or genuine missing grid cells. This helper reparameterizes the
*existing* piecewise-linear surface (not the CT) with a fixed set of
original physical vertices. It keeps every boundary and hole fixed,
locks extreme input triangles instead of trying to hide geometry faults,
and seeks a lower metric distortion. It accepts a new chart only if both
area-weighted RMS and the 95th-percentile per-triangle RMS log stretch improve or
do not worsen (RMS must strictly improve). The 3D XYZ vertices and full
valid-quad connectivity are identical in the OBJ output. OBJ texture
coordinates are metric UV in native voxel units, y increasing down; not
normalized image texture coordinates.

The default is exact geometry + metric UV OBJ. Optional TIFXYZ is a
**sampled** representation, not a byte-identical physical surface; it
uses barycentric inverse chart interpolation and only exports when the
dense matched-support comparison passes a conservative one-native-voxel
maximum observed error, no conflicting overlapping sample, and identical
source-grid support. The maximum is over sampled points, not a universal
bound on unsampled continuous geometry. Finer raster factors may still
fail; the exact mesh remains available. The tool does not invent a
surface through gaps, identify winding identity, change a CT-derived
surface, repair damaged geometry, or claim legibility.

## Why complementary

The official Vesuvius open-problems page identifies low-distortion near-
isometric flattening as a necessary step. The production Volume
Cartographer flatboi source uses an initial grid UV, the SLIM symmetric
Dirichlet objective, and rasterization of valid quads at source sampling
density. Its surface-mode comments explicitly call out the difficulties
of interior holes and the optional inpaint path. Our tool follows the
same valid-full-quad diagonal but focuses on fixed all-boundaries,
holes, refusal, and geometry-preserving exact UV output rather than
discovery or tracing.

References:
- https://scrollprize.org/2026_open_problems (2D Parameterization and Flattening).
- https://github.com/ScrollPrize/villa/blob/main/volume-cartographer/libs/flatboi/flatboi.cpp
- https://github.com/ScrollPrize/villa/blob/main/volume-cartographer/core/include/vc/core/util/SurfaceMeshing.hpp
  (observed blob `36dfbb2fc36289f4619ff033cdf8f02fa763b455` identifies full
  valid quads and exact diagonal).

No production flatboi executable or libigl was installed in the benchmark
environment, so the actual rerun of stock SLIM is **NOT_RUN**. This is not
a superiority or speed claim against stock flatboi. The actual published
input grids and two same-constraint numerical reference comparisons
(cotangent harmonic and independent symmetric-Dirichlet scipy L-BFGS)
are included for context. The latter is not stock SLIM and its optimizer
sometimes stops early; the results are not an optimized SLIM comparison.

## Measured controls

Six existing real geometry cases: four public PHerc1447 grids from
original volume 20250521151220 (including disconnected or damaged cases),
and two independent public exposed fragment PPM controls. These are geometry
comparisons only, not an ink-detection benchmark.
The four PH1447 grids are from one scroll, not four independent scrolls.
The accepted algorithm was developed on w058/w060 and Frag4; Frag5 and
the z_dbg holdout were then evaluated without changing parameters. The
table includes all cases. RMS is area-weighted sqrt(mean(log(s)^2)) for
the two singular values, s, mapping intrinsic metric triangle
coordinates into flat metric UV. Lower is better. The "metric" values
are on the exact UV mesh, before regridding.

| Public geometry | triangles | original RMS | metric RMS | harmonic RMS | SD-LBFGS RMS | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PH1447 w058 | 142,548 | .11917 | .09308 | .09767 | .10463 | exact OBJ accepted |
| PH1447 w060 | 148,790 | .11257 | .08526 | .09113 | .09721 | exact OBJ accepted |
| PH1447 auto-grown | 27,316 | .00668 | .00624 | .00778 | .00625 | accepted; small gain |
| Frag4 exposed | 32,258 | .08336 | .06828 | .06889 | .07503 | accepted |
| Frag5 exposed | 450 | .05862 | .05048 | .05197 | .05047 | accepted; SD essentially tied |
| PH1447 damaged z_dbg | 52,306 | .49965 | .49976 | .49994 | .49962 | **refused** |

The area fraction with both singular values within 10% of ideal rose
from .6042 to .8559 (w058), .6207 to .8717 (w060), .6546 to .9297
(Frag4) and .8770 to .9671 (Frag5). On w058 and w060, RMS fell 21.9%
and 24.3% relative to the published initial grid; 4.7% and 6.4% versus
the harmonic comparator. Some metric measures, such as anisotropy,
favor the harmonic comparator. No claim of superiority on every metric.
One-thread wall was about 6.5 s per full ~145k-triangle grid, including
solver, raster preview and statistics, but excluding upstream file I/O.
The measured CPU/BLAS and hardware may differ from other computers.

All output UV triangle determinants were positive. The accepted
reparameterizations retain every original hole and mask; the complete
valid-quad mesh has identical native coordinates in the OBJ.
w058/w060 contain 3/4 quad components. The almost-isometric auto-grown
control contains 2 quad components, 10 enclosed holes, 9,802 missing
vertices; it preserved all. The damaged z_dbg has 41 quad components and
7 enclosed holes and is explicitly refused.

### Native geometry and CT preservation, not ink

At source pitch 20, w058/w060 raster previews have p95 matched chart
deviation .627/.628 native voxel but maxima 6.88/7.79; **do not use these
TIFXYZ previews**. At 4x finer pitch 5, p95 deviation falls to
.095/.095 over 4,567,387 / 4,767,331 matching subgrid points, with
99.9915% / 99.9880% within one voxel; maxima 2.219 / 2.524 still fail
the conservative default. Exact OBJ remains the recommended accepted
output on these two examples. The optional finer TIFXYZ would need
a stronger independently justified raster strategy.

At the source pitch, the auto-grown geometry has max .596 voxel,
Frag4 max .053 and Frag5 max .271 over the dense subgrid check, and
are below the one-voxel sampled threshold. Real CLI smoke checks on
autogrown/w058/z_dbg confirmed: autogrown exact OBJ and TIFXYZ accepted,
w058 exact OBJ accepted but TIFXYZ refused, z_dbg chart refused. OBJ
source XYZ float32 values and face indices matched exactly. TIFXYZ
source mask roundtripped exactly on auto-grown.

For actual standardized 3.24 um Frag4 CT, exact chart vs regridded
native center-plane images over 65,025 sample positions gave RMS gray
error .0523 (uint8 0-255 scale), p95 absolute error .0175 and correlation
.9999996. For native public PH1447 local CT, same-chart coarse previews
(5,367/4,886 common sites) had RMS 3.94/1.96 and finer previews
(21,800/19,831 common sites) gave .642/.551, correlation
.999879/.999839. These are geometry-driven render-fidelity comparisons,
not evidence of an improved ink signal, better letter recognition or
winding reconstruction.

Aggregate complete measurements are in `benchmark.json`,
`standard_baselines.json`, `dense_check.json`, `fine_check.json`,
`native_render.json`, `fine_ct.json`, and `cli_real_smoke.json`.

## Usage & reproduction

Python 3.11+ with NumPy, SciPy, Pillow (measured NumPy 2.3.5,
SciPy 1.17.0); one BLAS thread recommended for predictable usage.
A source TIFXYZ folder must have x/y/z.tif and meta.json with positive
isotropic `scale` (inverse voxel sampling pitch). Negative or
non-finite coordinates are invalid; optional mask.tif is honored.

    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m unittest -v test_metric_flatten
    python metric_flatten.py input.tifxyz review_output
    python metric_flatten.py input.tifxyz review_raster --raster-factor 1

The output path must not exist. Review `report.json`; exact `metric.obj`
exists only for an accepted chart, and `metric.tifxyz` only if a requested
sampled raster passes its gate. Exact chart solve/export is independent of
coarse sampling, which may be refused without losing the exact mesh. The
new TIFXYZ metadata contains only regenerated format/type, scale, bbox
and deterministic output UUID. An explicit scalar source-declared
`volume` and/or `target_volume` binding is preserved verbatim (including
any base-scale selector), never inferred or treated as independently
verified. Stale source area/identity fields are not copied. The source
geometry and metadata hashes, source UUID and declared volume binding
are recorded in report.json. Open output only on the source's verified
acquisition. `--raster-factor 2` or `4` use finer scale,
up to 16 times the original grid memory. Exact mesh is standard OBJ with
metric UV; full production VC3D import/render has not been run here.
Use the known source acquisition and preserve original mesh when reviewing.

The source manifest identifies public original geometry and optional
CT control inputs, with exact byte/hash provenance. It contains no
coordinate material or CT contents. To prepare geometry from upstream
public data (only when access/terms permit):

    python prepare_public_geometry.py data
    python reproduce_benchmark.py data replay.json

The optional preparation script uses bounded verified reads and was NOT
rerun in this task; benchmark used independently verified existing local
public source copies. To reproduce CT comparisons, assemble the indicated
official uint8 ZYX chunks into the specified native crop arrays, using the
source manifest; the script verifies NPY checksums:

    python reproduce_native_ct.py data ct-replay.json --frag4-ct Frag4-u8.npy --ph1447-ct PH1447-native.npy

All CT and geometry sources used for these comparisons are identified public
Vesuvius Challenge controls. The independently sourced data themselves are not
redistributed in this source package and are not covered by the source-code
license. Respect Vesuvius Challenge data terms, including CC BY-NC where stated.

### Geometry-only illustration

![Fixed physical mesh, original versus refined UV stretch](docs/public-geometry-metric-comparison.png)

[Figure attribution and CC BY-NC license](docs/FIGURE-LICENSE.md). The source code is MIT.

The optional before/after figure plots the RMS log stretch for the same
source triangles in their original grid-index positions, using a common
color scale. It is not a CT render or an ink prediction. Its geometry
derives from Vesuvius Challenge public PHerc1447 w058/w060 meshes and the
data-license provenance is CC BY-NC; the PNG is distributed separately
from source code. To regenerate it from the prepared public geometry:

    python generate_stretch_figure.py data public-geometry-metric-comparison.png

The figure may differ slightly in text rendering across font/Pillow
versions; numerical colors and metrics are computed directly from the
verified geometry.

## Method and limitations

For each valid complete quad we build two triangles with the released
meshGrid diagonal. The reference local 2D triangle is constructed from
the 3D edge lengths/cross-product (no learned model). Alternating nearest
2D rotation and sparse global least-squares updates minimize
area-weighted ARAP Frobenius energy. Boundary/hole vertices and every
vertex touching an initial triangle with any singular stretch outside
[2/3,1.5] are fixed. A damped step requires positive triangle determinant,
area ratio between 1/4 and 4 of the input triangle, singular values
between .2 and 5 unless already more extreme, and condition ≤10 unless
already worse. No worst-case extreme input fault is repaired. The
same constant constraints are retained for all panels. Inverse
rasterization checks matching validity masks and conflicting overlapping
3D locations before export. The exact OBJ geometry remains the primary
output. Strictly positive triangle determinants with fixed domain
boundaries do not by themselves prove input 3D sheet identity or absence
of 3D self-intersections. This tool is not a replacement for expert
review or the established stock SLIM/flatboi workflow.
