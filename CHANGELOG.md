# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Maintained from 0.1.1 onward; earlier entries list release dates only (see git history).

## [Unreleased]

### Added

- The npm package carries `LICENSE` and `THIRD-PARTY-NOTICES`: the crates compiled into the WebAssembly module, with their
  licence texts, taken from the build being packed.

### Fixed

- WebAssembly: an array where an object belongs (a point given as `[1, 2]`) was read as the object's fields in order; it is refused
  (`malformed_input`, at its position).

## [0.8.1] - 2026-12-26

### Fixed

- `polygons_intersect` could report an overlap when a polygon only touched the other's edge with a vertex it lists twice
  in a row.

### Changed

- `polygons_intersect` rules out edges and vertices by their bounding boxes before the exact orientation predicates. The
  answers are the same; polygons of many vertices whose boxes overlap but which do not are decided several times faster.

## [0.8.0] - 2026-12-23

### Added

- `inscribed::pole_of_inaccessibility`: the largest circle that fits inside a polygon (exterior ring plus holes), to a
  given precision -- the interior point farthest from the boundary and its distance to it.
- `inscribed::inscribed_circles`: up to a requested number of circles inside a polygon, largest first, with disjoint
  interiors -- each is the largest that fits beside the ones before it. A compact stand-in for a shape.
- WebAssembly: `inscribed_circles(exterior, holes?, max_circles?, precision?)` returns the same circles as
  `{ center, radius }` objects. `max_circles` defaults to 1 and `precision` to 1e-4 of the larger bounding-box side.
  It refuses with three codes new to this package, now also in `codes()`: `insufficient_data` (fewer than 3 points),
  `degenerate_data` (an exterior without area) and `parameter_out_of_range` (`max_circles` below 0, `precision` not
  above 0).

### Changed

- WebAssembly refusals name one place one way, whatever the reason: a coordinate of the wrong type in `point` is
  `point.y`, as a NaN there already was, instead of `y`.

## [0.7.0] - 2026-11-09

### Fixed

- `offset::offset_polygon`, `offset_polygon_miter`, `offset_edge` and `line_intersection` judged
  degeneracy against an absolute 1e-10 on lengths, areas and cross products alike, so a polygon
  with sides under about 1e-5 (a part in meters, a feature in a unit chosen for something else)
  came back unchanged or empty, and two perpendicular lines were called parallel. The floors now
  follow the polygon's size, and directions are parallel when the sine of the angle between them
  is under 1e-12; the rings are the same in any unit (scaled by a power of two, they are equal
  ring for ring). A segment is projected on however short it is; only one with no length is a point.
- `collision::polygons_overlap` allowed touching up to an absolute 1e-6, so two polygons under a
  micrometre across (in meters) never overlapped however deep they sat in each other. The default
  allowance is 1e-7 of the smaller polygon's extent; `polygons_overlap_with_tolerance` still takes
  yours, in the unit of the coordinates. Separating-axis tests skipped every edge under 1e-15, so
  polygons with sides under that (a feature in meters, in a unit chosen for something else) had no
  axis left and always overlapped; only an edge with no length is skipped now. `Vector2::normalized`
  and `Vector3::normalized` returned the zero vector for any vector shorter than 1e-15; only one
  with no length does now.
- `polygon::centroid` and `polygon::centroid_with_holes` returned `None` for any polygon whose
  area was below an absolute 1e-15, which is every polygon with sides under about 3e-8 (a part
  in meters, a cell in a unit chosen for something else). Degeneracy is now judged against the
  polygon's own size: the area has to exceed 1e-12 of the cross products it is summed from
  (for holes, of the exterior's area), so the centroid does not depend on the unit.

### Added

- `VERSION`: the crate's own version (`CARGO_PKG_VERSION`) as a constant at the
  crate root, so a consumer can report what it was built against without
  reading a lock file -- which names the wrong version once the crate is linked
  from another package.

## [0.6.2] - 2026-10-16

### Fixed

- `polygons_intersect` answers exactly, as the README says: two polygons
  whose boundaries never cross transversally were judged by sampling vertices
  and edge midpoints, so two identical squares — or a polygon lying inside
  another along shared edges — were reported as not overlapping (a placement
  check would accept a part stacked on another). It now splits each boundary
  at the other's vertices and decides each piece exactly: inside the other
  polygon, or along its edge with both interiors on the same side.

## [0.6.1] - 2026-10-16

### Fixed

- A result the package fails to hand back to JavaScript is refused as
  `internal`, not as `malformed_input` with `parameter: "result"` — the fault
  is the package's, not the caller's input. `internal` joins the refusal codes
  (`codes()`, the README table).

## [0.6.0] - 2026-10-16

### Added

- `codes()`: every refusal `code` the package throws, with the fields that
  can come with it -- `{ refusals: [{ code, fields }], violations: [] }`, the
  shape every engine package shares -- built from the table the refusals are
  built from, so a caller that translates codes can check its list against the
  package's.

### Fixed

- The README lists `value_not_finite`, which the package throws, and the
  `index` a `malformed_input` carries inside an array; a test keeps the table
  and `codes()` equal.

## [0.5.0] - 2026-10-13

### Added

- `collision::boundary_distance(a, b)`: the minimum distance between the
  boundaries of two polygons -- the clearance between two shapes side by side,
  or between a shape and the hole it sits in. `0` when the boundaries touch or
  cross; a point or a segment is measured as such; `None` for an empty input.
  WebAssembly: `boundary_distance(polyA, polyB)` (throws `empty_input`).

## [0.4.1] - 2026-10-07

### Fixed

- WebAssembly: a value of the wrong type inside an argument -- a `null` or a
  string where a number belongs (`points[1].y`), or a missing field -- is refused as
  `malformed_input` with `parameter` naming the field and `index` its position in
  its array. It named only the argument ("invalid type: null, expected f64"),
  so a caller could not say which row was wrong.

## [0.4.0] - 2026-10-03

### Fixed

- **Breaking (WASM):** a NaN or ±Infinity anywhere in an argument is refused
  with `value_not_finite` (`parameter` the path to it, `index`), as in the
  other bindings; a NaN point used to read as "outside" and `polygon_bounds`
  dropped NaN vertices. `transform_points` checks `tx`, `ty` and `angle` too.
- **Breaking (WASM):** a point with a key other than `x` and `y` is refused
  (`malformed_input`); an extra `z` used to be dropped.

## [0.3.0] - 2026-09-30

### Changed

- **Breaking:** the WebAssembly functions throw an `Error` carrying a stable
  `code` (`malformed_input`, `empty_input`) and the `parameter` it is about,
  instead of a bare string. `err.message` reads as before, but `String(err)`
  now starts with `Error: `.

- The README says a browser without a bundler is not supported (the package
  loads its `.wasm` through an ES module import, which browsers refuse), instead
  of listing only the environments that work.

## [0.2.1] - 2026-09-30

### Changed

- The publishing workflow runs the README's JavaScript examples against the
  built package before it publishes, so an example that throws is caught
  before a reader copies it.

### Fixed

- The README's JavaScript example imported a default `init` and called
  `await init()`. This package has no default export -- it initialises when it
  is imported, in Node and in bundlers alike -- so the example threw
  `init is not a function` on its first line. It now imports the functions
  directly.
- The README's Rust example did not compile: `polygon::Polygon2D` and
  `collision::sat_overlap` do not exist and `AABB2::new` takes four numbers.
  It now uses the polygon functions over `(x, y)` slices. The Quick Start
  pointed at the git repository instead of the published crate.
  The README's Rust examples are now compiled and run with the doc-tests,
  so an example that stops matching the API fails CI.

## [0.2.0] - 2026-09-29

### Changed

- **Every exported WASM function declares its parameter types.** Inputs were
  typed `any`, so a point given as `[x, y]` instead of `{ x, y }` compiled and
  failed at run time. Points are `Point2D` and polygons `Point2D[]`.
  **TypeScript code that passed a wrong shape now fails to compile**; the
  runtime path is unchanged.
- The publishing workflow now also fails if an exported function takes a
  parameter typed `any` (`check-typed-dts.sh`).

## [0.1.6] - 2026-09-20

### Added

- **Every exported WASM function declares its return type.** They were typed
  `(...) => any`, with the output's field *names* in the doc comment and the
  element types only in the README -- so a consumer's wrong assumption about a
  result's shape compiled and shipped. `as` is the only thing that can be
  written against `any`, and it is exactly the construct that silences this.

  The declarations are derived from the structs the binding already
  serialises, so there is no second copy to drift: `tsify` emits the interface
  and `unchecked_return_type` names it in the signature. The runtime path is
  unchanged -- same serializer, same bytes. An optional field is declared
  `T | undefined`, which is what the binding sends.

  A publish-path check (`scripts/check-typed-dts.sh`) fails the release if any
  exported function returns `any`, or if a declaration names a type the file
  does not declare. It runs before publishing rather than beside it in CI,
  because the two run on the same push.

  Inputs remain `any`; they are validated at the boundary.

## [0.1.5] - 2026-09-07

### Changed

- **`getrandom` is now 0.4** on WebAssembly targets, reaching the browser entropy
  source through its `wasm_js` crate feature alone; the
  `RUSTFLAGS --cfg getrandom_backend="wasm_js"` that 0.3 required is no longer
  needed.
- **The minimum supported Rust version is now declared as 1.89** and is verified
  by building on that exact toolchain; 1.88 and below fail. The requirement comes
  from `nalgebra` 0.35's `wide`/`safe_arch` chain. The crate previously declared
  no `rust-version` at all, so this makes an existing requirement explicit rather
  than raising one.
- Bump `nalgebra` dependency from 0.33 to 0.35 (dependency freshness sweep).
  No API changes required — `Point`/`Matrix` usage is unaffected across the
  two minor versions.

## [0.1.4] - 2026-08-15

Recorded retroactively: 0.1.4 was published without a changelog entry, and this
one is reconstructed from the release commit (`cedf349`). Contents come from that
commit, not from a contemporary note.

### Added

- `polygons_intersect` — exact overlap test for concave polygons, replacing the
  convex-only approximation for inputs that are not convex.
- WebAssembly bindings for `polygons_intersect`, `polygon_bounds` and
  `transform_points`, bringing the exposed function count to six.

## [0.1.3] - 2026-07-05

### Fixed

- npm: expose the `./package.json` subpath in the `exports` map so tools
  that `require('<pkg>/package.json')` (license scanners, version
  reporters) keep working alongside the conditional exports introduced in
  the previous release (`ERR_PACKAGE_PATH_NOT_EXPORTED`).

## [0.1.2] - 2026-07-05

### Fixed

- **npm packaging — Node-compatible entry.** The npm package previously
  shipped only the wasm-bindgen *bundler*-target output, whose static
  `.wasm` import fails on Node's CJS path (`tsx`/`ts-node` in non-ESM
  packages) with an opaque `SyntaxError: Invalid or unexpected token`.
  The package now additionally ships the *nodejs*-target CJS glue under
  `node/` and routes Node consumers to it via a conditional `exports`
  map (`node` → CJS with filesystem wasm loading, `default` → bundler
  ESM). `require()`, native ESM `import`, and CJS TS runners all work
  without loader hooks. A pre-publish smoke test (CJS `require` + ESM
  `import`) now guards this path in CI. Rust API unchanged.


## [0.1.1] - 2026-06-10

### Changed

- WASM: dropped legacy `*_json` parameter-name suffixes — exported functions
  take native JS objects/arrays, and JSON-string arguments are now rejected
  early with a descriptive error.
- Dependency: `robust` manifest floor aligned to 1.2.

## Earlier releases

- 0.1.0 — 2026-05-05
