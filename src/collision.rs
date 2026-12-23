//! Collision detection for 2D polygons.
//!
//! # Algorithms
//!
//! - **SAT (Separating Axis Theorem)**: Exact overlap test for convex polygons.
//!   For concave polygons, it tests the convex hull approximation.
//! - **AABB broad phase**: Fast rejection using bounding boxes.
//!
//! # References
//!
//! - Ericson (2005), "Real-Time Collision Detection", Ch. 4.4
//! - Gottschalk, Lin, Manocha (1996), "OBB-Tree: A Hierarchical Structure
//!   for Rapid Interference Detection"

use crate::polygon::contains_point;
use crate::primitives::{AABB2, AABB3};
use crate::robust::orient2d;

/// Checks if two convex polygons overlap using the Separating Axis Theorem.
///
/// Returns `true` if the polygons overlap (not just touching).
/// Uses a tolerance to allow touching without reporting overlap: 1e-7 of the
/// smaller polygon's extent, so the answer is the same in every unit. Use
/// [`polygons_overlap_with_tolerance`] for an allowance of your own, in the
/// unit of the coordinates.
///
/// For concave polygons, this tests the convex hull — it may produce
/// false positives but never false negatives. When exact overlap on
/// **concave** simple polygons is required (e.g. nesting/packing checks
/// where a part nested inside another's notch must *not* be reported),
/// use [`polygons_intersect`] instead.
///
/// # Complexity
/// O(n + m) where n, m are vertex counts
///
/// # Reference
/// Ericson (2005), Real-Time Collision Detection, Ch. 4.4
pub fn polygons_overlap(poly_a: &[(f64, f64)], poly_b: &[(f64, f64)]) -> bool {
    let extent = |points: &[(f64, f64)]| {
        aabb_from_tuples(points).map_or(0.0, |b| (b.max.x - b.min.x).max(b.max.y - b.min.y))
    };
    let tolerance = 1e-7 * extent(poly_a).min(extent(poly_b));
    polygons_overlap_with_tolerance(poly_a, poly_b, tolerance)
}

/// Exact overlap test for two **simple polygons**, convex *or concave*.
///
/// Unlike [`polygons_overlap`] (SAT), which tests each input's *convex hull*
/// and therefore over-reports for concave shapes, this predicate respects the
/// true boundaries. It reports `true` iff the polygons' boundaries properly
/// cross **or** one polygon's interior overlaps the other's.
///
/// Touching without penetrating — shared edges or vertices — is **not**
/// overlap: edge crossings use a strict (proper) intersection test, and the
/// interior test samples points with strict-interior (open) point location, so
/// a boundary-only contact is excluded. This matches the semantics required by
/// nesting/packing self-checks, where parts that merely abut must not be flagged.
///
/// Without a proper crossing, the boundaries meet only at input vertices and
/// along shared (collinear) edge pieces. Each polygon's boundary is split at
/// the other's vertices lying on it; the polygons overlap exactly when some
/// piece of either boundary has the other polygon's interior beside it on its
/// own interior side -- a piece whose midpoint lies strictly inside the other
/// polygon, or a piece lying along an edge of the other polygon with both
/// interiors on the same side (two identical squares). Every split point is an
/// input vertex, so the shared-edge decision uses only exact orientation
/// predicates. Holes are not considered (outer boundaries only).
///
/// # Complexity
/// O(n · m) where n, m are vertex counts (broad-phase AABB reject first).
///
/// # Reference
/// O'Rourke (1998), "Computational Geometry in C", Ch. 7 — segment
/// intersection and point-in-polygon.
pub fn polygons_intersect(poly_a: &[(f64, f64)], poly_b: &[(f64, f64)]) -> bool {
    if poly_a.len() < 3 || poly_b.len() < 3 {
        return false;
    }

    // Broad phase: disjoint bounding boxes cannot overlap.
    let (Some(aabb_a), Some(aabb_b)) = (aabb_from_tuples(poly_a), aabb_from_tuples(poly_b)) else {
        return false;
    };
    if !aabb_a.intersects(&aabb_b) {
        return false;
    }

    // Narrow phase 1: any pair of edges properly crosses → overlap. An edge
    // clear of the other polygon's box crosses none of its edges.
    let n = poly_a.len();
    let m = poly_b.len();
    for i in 0..n {
        let a0 = poly_a[i];
        let a1 = poly_a[(i + 1) % n];
        if clear_of_box(a0, a1, &aabb_b) {
            continue;
        }
        for j in 0..m {
            let b0 = poly_b[j];
            let b1 = poly_b[(j + 1) % m];
            if segments_properly_intersect(a0, a1, b0, b1) {
                return true;
            }
        }
    }

    // Narrow phase 2: no proper crossing. The overlap region, if any, is
    // bordered by a piece of one boundary with the other polygon's interior
    // beside it on that piece's interior side.
    boundary_borders_interior(poly_a, poly_b, &aabb_b)
        || boundary_borders_interior(poly_b, poly_a, &aabb_a)
}

/// Whether the segment `a`-`b` lies wholly beyond one side of `aabb`.
fn clear_of_box(a: (f64, f64), b: (f64, f64), aabb: &AABB2) -> bool {
    a.0.max(b.0) < aabb.min.x
        || a.0.min(b.0) > aabb.max.x
        || a.1.max(b.1) < aabb.min.y
        || a.1.min(b.1) > aabb.max.y
}

/// Twice the signed area: positive for a counter-clockwise ring.
fn signed_area2(polygon: &[(f64, f64)]) -> f64 {
    let n = polygon.len();
    (0..n)
        .map(|i| {
            let (a, b) = (polygon[i], polygon[(i + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum()
}

/// Whether `point` lies on the closed segment `a`-`b` (exact collinearity).
/// The comparisons come first: most points are ruled out by them, and the
/// exact predicate costs far more.
fn on_segment(point: (f64, f64), a: (f64, f64), b: (f64, f64)) -> bool {
    point.0 >= a.0.min(b.0)
        && point.0 <= a.0.max(b.0)
        && point.1 >= a.1.min(b.1)
        && point.1 <= a.1.max(b.1)
        && orient2d(a, b, point).is_collinear()
}

/// With no proper crossing between the boundaries: whether some piece of
/// `probe`'s boundary -- its edges split at `target`'s vertices lying on them
/// -- has `target`'s interior beside it on `probe`'s interior side.
/// `target_box` is `target`'s bounding box.
fn boundary_borders_interior(
    probe: &[(f64, f64)],
    target: &[(f64, f64)],
    target_box: &AABB2,
) -> bool {
    // The interior lies left of each edge for a counter-clockwise ring.
    let side = |polygon: &[(f64, f64)]| signed_area2(polygon).signum();
    let (probe_side, target_side) = (side(probe), side(target));
    let n = probe.len();
    let m = target.len();
    for i in 0..n {
        let a0 = probe[i];
        let a1 = probe[(i + 1) % n];
        if clear_of_box(a0, a1, target_box) {
            continue;
        }
        let (dx, dy) = (a1.0 - a0.0, a1.1 - a0.1);
        let length2 = dx * dx + dy * dy;
        if length2 == 0.0 {
            continue;
        }
        // The edge's pieces: split at the target's vertices strictly inside it.
        let mut cuts: Vec<(f64, (f64, f64))> = target
            .iter()
            .filter(|&&v| v != a0 && v != a1 && on_segment(v, a0, a1))
            .map(|&v| (((v.0 - a0.0) * dx + (v.1 - a0.1) * dy) / length2, v))
            .collect();
        cuts.sort_by(|x, y| x.0.total_cmp(&y.0));
        let points: Vec<(f64, f64)> = std::iter::once(a0)
            .chain(cuts.into_iter().map(|(_, v)| v))
            .chain(std::iter::once(a1))
            .collect();
        for piece in points.windows(2) {
            let (s0, s1) = (piece[0], piece[1]);
            // A vertex the target repeats splits the edge twice in one place;
            // a point has no interior beside it.
            if s0 == s1 {
                continue;
            }
            // A piece along an edge of the target: overlap iff both interiors
            // lie on the same side of the shared line.
            let shared = (0..m).find(|&j| {
                let (b0, b1) = (target[j], target[(j + 1) % m]);
                on_segment(s0, b0, b1) && on_segment(s1, b0, b1)
            });
            if let Some(j) = shared {
                let (b0, b1) = (target[j], target[(j + 1) % m]);
                let same_direction = dx * (b1.0 - b0.0) + dy * (b1.1 - b0.1) > 0.0;
                if same_direction == (probe_side == target_side) {
                    return true;
                }
                continue;
            }
            let mid = ((s0.0 + s1.0) * 0.5, (s0.1 + s1.1) * 0.5);
            if strictly_inside(mid, target) {
                return true;
            }
        }
    }
    false
}

/// Proper (strict) segment intersection: `true` only when the two open segments
/// cross transversally. Shared endpoints and collinear overlaps do **not**
/// count. Uses exact orientation predicates (Shewchuk) for robustness.
fn segments_properly_intersect(
    a0: (f64, f64),
    a1: (f64, f64),
    b0: (f64, f64),
    b1: (f64, f64),
) -> bool {
    // Segments whose boxes are apart do not meet. Touching boxes stay in: the
    // predicates decide those.
    if a0.0.max(a1.0) < b0.0.min(b1.0)
        || b0.0.max(b1.0) < a0.0.min(a1.0)
        || a0.1.max(a1.1) < b0.1.min(b1.1)
        || b0.1.max(b1.1) < a0.1.min(a1.1)
    {
        return false;
    }
    let straddles = |p0, p1, q0, q1| {
        let (d0, d1) = (orient2d(p0, p1, q0), orient2d(p0, p1, q1));
        (d0.is_ccw() && d1.is_cw()) || (d0.is_cw() && d1.is_ccw())
    };
    straddles(b0, b1, a0, a1) && straddles(a0, a1, b0, b1)
}

/// Tests whether `point` lies in the **open interior** of a simple polygon —
/// strictly inside, excluding the boundary. Combines the boundary-inclusive
/// winding test with an explicit on-boundary rejection.
fn strictly_inside(point: (f64, f64), polygon: &[(f64, f64)]) -> bool {
    contains_point(polygon, point) && !point_on_boundary(point, polygon)
}

/// Tests whether `point` lies on any edge of the polygon (collinear with the
/// edge and within its extent).
fn point_on_boundary(point: (f64, f64), polygon: &[(f64, f64)]) -> bool {
    let n = polygon.len();
    (0..n).any(|i| on_segment(point, polygon[i], polygon[(i + 1) % n]))
}

/// SAT overlap test with configurable tolerance.
///
/// Returns `true` if the polygons overlap by more than `tolerance`.
pub fn polygons_overlap_with_tolerance(
    poly_a: &[(f64, f64)],
    poly_b: &[(f64, f64)],
    tolerance: f64,
) -> bool {
    if poly_a.len() < 3 || poly_b.len() < 3 {
        return false;
    }

    // Broad phase: AABB check
    if let (Some(aabb_a), Some(aabb_b)) = (aabb_from_tuples(poly_a), aabb_from_tuples(poly_b)) {
        let expanded_a = aabb_a.expand(tolerance);
        if !expanded_a.intersects(&aabb_b) {
            return false;
        }
    }

    // SAT: test edges from both polygons
    for polygon in [poly_a, poly_b] {
        let n = polygon.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let edge_x = polygon[j].0 - polygon[i].0;
            let edge_y = polygon[j].1 - polygon[i].1;

            // Axis = normal to edge (perpendicular). Only an edge with no length
            // has no normal; any other gives an axis that separates the polygons
            // or does not, however short it is in its unit.
            let len = edge_x.hypot(edge_y);
            if len <= 0.0 {
                continue;
            }
            let axis = (-edge_y / len, edge_x / len);

            // Project both polygons onto axis
            let (min_a, max_a) = project_on_axis(poly_a, axis);
            let (min_b, max_b) = project_on_axis(poly_b, axis);

            // Check for separation gap.
            // Overlap on this axis = min(max_a, max_b) - max(min_a, min_b)
            // If overlap <= tolerance, treat as separated (allows touching).
            let overlap = max_a.min(max_b) - min_a.max(min_b);
            if overlap < tolerance {
                return false; // Separating axis found → no overlap
            }
        }
    }

    true // No separating axis found → overlap
}

/// Computes the overlap depth (penetration) between two convex polygons.
///
/// Returns the minimum translation distance to separate the polygons,
/// or `None` if they don't overlap.
///
/// # Complexity
/// O(n + m)
pub fn overlap_depth(poly_a: &[(f64, f64)], poly_b: &[(f64, f64)]) -> Option<f64> {
    if poly_a.len() < 3 || poly_b.len() < 3 {
        return None;
    }

    let mut min_depth = f64::INFINITY;

    for polygon in [poly_a, poly_b] {
        let n = polygon.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let edge_x = polygon[j].0 - polygon[i].0;
            let edge_y = polygon[j].1 - polygon[i].1;

            let len = edge_x.hypot(edge_y);
            if len <= 0.0 {
                continue;
            }
            let axis = (-edge_y / len, edge_x / len);

            let (min_a, max_a) = project_on_axis(poly_a, axis);
            let (min_b, max_b) = project_on_axis(poly_b, axis);

            let overlap = (max_a.min(max_b) - min_a.max(min_b)).max(0.0);
            if overlap <= 0.0 {
                return None; // Separated
            }
            min_depth = min_depth.min(overlap);
        }
    }

    if min_depth < f64::INFINITY {
        Some(min_depth)
    } else {
        None
    }
}

/// Minimum Euclidean distance between the **boundaries** of two polygons.
///
/// This is the clearance between two shapes that do not overlap -- two parts
/// side by side, or a part and the hole it sits in. It is `0` when the
/// boundaries touch or cross. It measures boundaries, not regions: for a
/// polygon strictly inside another it is the gap between them, not `0`, so
/// pair it with [`polygons_intersect`] when overlap matters.
///
/// A polygon with one vertex is a point, with two a segment. Returns `None`
/// when either polygon has no vertices.
///
/// # Complexity
/// O(n · m) where n, m are vertex counts.
///
/// # Reference
/// Ericson (2005), "Real-Time Collision Detection", §5.1.9 — closest points
/// of two segments (a crossing pair is at distance 0, otherwise the minimum is
/// attained at an endpoint of one of them).
pub fn boundary_distance(poly_a: &[(f64, f64)], poly_b: &[(f64, f64)]) -> Option<f64> {
    if poly_a.is_empty() || poly_b.is_empty() {
        return None;
    }
    let mut best = f64::INFINITY;
    for (a0, a1) in boundary_edges(poly_a) {
        for (b0, b1) in boundary_edges(poly_b) {
            if segments_properly_intersect(a0, a1, b0, b1) {
                return Some(0.0);
            }
            let d = point_segment_distance(a0, b0, b1)
                .min(point_segment_distance(a1, b0, b1))
                .min(point_segment_distance(b0, a0, a1))
                .min(point_segment_distance(b1, a0, a1));
            best = best.min(d);
        }
    }
    Some(best)
}

/// The closed boundary of `polygon` as segments; a single vertex yields one
/// degenerate segment, so a point is measured as a point.
fn boundary_edges(polygon: &[(f64, f64)]) -> impl Iterator<Item = ((f64, f64), (f64, f64))> + '_ {
    let n = polygon.len();
    let edges = if n <= 2 {
        n.saturating_sub(1).max(1)
    } else {
        n
    };
    (0..edges).map(move |i| (polygon[i], polygon[(i + 1) % n]))
}

/// Distance from `p` to the segment `a`–`b` (to `a` when the segment is a point).
pub(crate) fn point_segment_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len_sq = dx * dx + dy * dy;
    let t = if len_sq > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (cx, cy) = (a.0 + t * dx, a.1 + t * dy);
    ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt()
}

/// Checks if two AABBs overlap (broad-phase test).
///
/// # Complexity
/// O(1)
#[inline]
pub fn aabb_overlap(a: &AABB2, b: &AABB2) -> bool {
    a.intersects(b)
}

/// Projects a polygon onto an axis and returns (min, max) extent.
#[inline]
fn project_on_axis(polygon: &[(f64, f64)], axis: (f64, f64)) -> (f64, f64) {
    let mut min_proj = f64::INFINITY;
    let mut max_proj = f64::NEG_INFINITY;

    for &(x, y) in polygon {
        let proj = x * axis.0 + y * axis.1;
        min_proj = min_proj.min(proj);
        max_proj = max_proj.max(proj);
    }

    (min_proj, max_proj)
}

// ======================== 3D Collision ========================

/// Checks if two 3D AABBs overlap.
///
/// # Complexity
/// O(1)
#[inline]
pub fn aabb3_overlap(a: &AABB3, b: &AABB3) -> bool {
    a.intersects(b)
}

/// Checks if two 3D AABBs overlap with a tolerance margin.
///
/// Returns `true` if the boxes overlap by more than `tolerance` on all axes.
/// This allows touching (overlap ≤ tolerance) without reporting collision.
///
/// # Complexity
/// O(1)
pub fn aabb3_overlap_with_tolerance(a: &AABB3, b: &AABB3, tolerance: f64) -> bool {
    let overlap_x = a.max.x.min(b.max.x) - a.min.x.max(b.min.x);
    let overlap_y = a.max.y.min(b.max.y) - a.min.y.max(b.min.y);
    let overlap_z = a.max.z.min(b.max.z) - a.min.z.max(b.min.z);
    overlap_x > tolerance && overlap_y > tolerance && overlap_z > tolerance
}

/// Checks if a 3D AABB is fully contained within a boundary AABB.
///
/// Returns `true` if `inner` fits completely inside `boundary`.
///
/// # Complexity
/// O(1)
#[inline]
pub fn aabb3_within(inner: &AABB3, boundary: &AABB3) -> bool {
    boundary.contains(inner)
}

/// Checks if a 3D AABB fits within a boundary with a margin.
///
/// Returns `true` if `inner` fits inside `boundary` shrunk by `margin`.
///
/// # Complexity
/// O(1)
pub fn aabb3_within_with_margin(inner: &AABB3, boundary: &AABB3, margin: f64) -> bool {
    inner.min.x >= boundary.min.x + margin
        && inner.min.y >= boundary.min.y + margin
        && inner.min.z >= boundary.min.z + margin
        && inner.max.x <= boundary.max.x - margin
        && inner.max.y <= boundary.max.y - margin
        && inner.max.z <= boundary.max.z - margin
}

/// Computes AABB from tuple points.
fn aabb_from_tuples(points: &[(f64, f64)]) -> Option<AABB2> {
    let first = points.first()?;
    let mut min_x = first.0;
    let mut min_y = first.1;
    let mut max_x = first.0;
    let mut max_y = first.1;

    for &(x, y) in points.iter().skip(1) {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }

    Some(AABB2::new(min_x, min_y, max_x, max_y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f64, y: f64, size: f64) -> Vec<(f64, f64)> {
        vec![(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
    }

    fn triangle(x: f64, y: f64, size: f64) -> Vec<(f64, f64)> {
        vec![(x, y), (x + size, y), (x + size / 2.0, y + size)]
    }

    /// A ring that repeats a vertex touches where the ring without it touches,
    /// whichever way its edges leave that vertex.
    #[test]
    fn a_repeated_vertex_on_an_edge_is_a_touch() {
        let a = square(0.0, 0.0, 10.0);
        let once = vec![(15.0, 4.0), (10.0, 5.0), (15.0, 0.0), (20.0, 3.0)];
        let mut twice = once.clone();
        twice.insert(1, once[1]);
        for b in [&once, &twice] {
            assert!(!polygons_intersect(&a, b), "{b:?}");
            assert!(!polygons_intersect(b, &a), "{b:?}");
        }
        let inside: Vec<_> = twice.iter().map(|p| (p.0 - 1.0, p.1)).collect();
        assert!(polygons_intersect(&a, &inside));
    }

    #[test]
    fn test_overlapping_squares() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(5.0, 5.0, 10.0);
        assert!(polygons_overlap(&a, &b));
    }

    #[test]
    fn test_separated_squares() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(20.0, 0.0, 10.0);
        assert!(!polygons_overlap(&a, &b));
    }

    #[test]
    fn test_touching_squares() {
        // Touching = not overlapping (within tolerance)
        let a = square(0.0, 0.0, 10.0);
        let b = square(10.0, 0.0, 10.0);
        assert!(!polygons_overlap(&a, &b));
    }

    #[test]
    fn test_contained_square() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(2.0, 2.0, 3.0);
        assert!(polygons_overlap(&a, &b));
    }

    #[test]
    fn test_triangle_overlap() {
        let a = triangle(0.0, 0.0, 10.0);
        let b = triangle(5.0, 0.0, 10.0);
        assert!(polygons_overlap(&a, &b));
    }

    #[test]
    fn test_triangle_no_overlap() {
        let a = triangle(0.0, 0.0, 10.0);
        let b = triangle(20.0, 0.0, 10.0);
        assert!(!polygons_overlap(&a, &b));
    }

    #[test]
    fn test_degenerate_polygons() {
        let a = vec![(0.0, 0.0), (1.0, 0.0)]; // Not a polygon
        let b = square(0.0, 0.0, 10.0);
        assert!(!polygons_overlap(&a, &b));
    }

    #[test]
    fn test_tolerance_effect() {
        let a = square(0.0, 0.0, 10.0);
        // Slightly overlapping by 0.5 units
        let b = square(9.5, 0.0, 10.0);
        // With default tolerance 1e-6, should overlap
        assert!(polygons_overlap(&a, &b));
        // With large tolerance, should NOT overlap
        assert!(!polygons_overlap_with_tolerance(&a, &b, 1.0));
    }

    #[test]
    fn test_overlap_depth_overlapping() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(7.0, 0.0, 10.0);
        let depth = overlap_depth(&a, &b);
        assert!(depth.is_some());
        assert!((depth.unwrap() - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_overlap_depth_separated() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(20.0, 0.0, 10.0);
        assert!(overlap_depth(&a, &b).is_none());
    }

    #[test]
    fn test_aabb_overlap() {
        let a = AABB2::new(0.0, 0.0, 10.0, 10.0);
        let b = AABB2::new(5.0, 5.0, 15.0, 15.0);
        assert!(aabb_overlap(&a, &b));

        let c = AABB2::new(20.0, 20.0, 30.0, 30.0);
        assert!(!aabb_overlap(&a, &c));
    }

    // ============ Exact (concave-correct) polygon intersection ============

    /// L-shaped concave polygon: bottom row (y 0–1) plus left column (x 0–1),
    /// leaving a concave notch over x∈(1,3), y∈(1,3).
    fn l_shape() -> Vec<(f64, f64)> {
        vec![
            (0.0, 0.0),
            (3.0, 0.0),
            (3.0, 1.0),
            (1.0, 1.0),
            (1.0, 3.0),
            (0.0, 3.0),
        ]
    }

    #[test]
    fn test_intersect_identical_polygons_overlap() {
        let sq = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)];
        assert!(polygons_intersect(&sq, &sq));
        // The same square traversed clockwise: still the same region.
        let cw = [(0.0, 0.0), (0.0, 2.0), (2.0, 2.0), (2.0, 0.0)];
        assert!(polygons_intersect(&sq, &cw));
        let tri = [(0.1, 0.3), (5.7, 0.3), (2.9, 4.1)];
        assert!(polygons_intersect(&tri, &tri));
    }

    #[test]
    fn test_intersect_contained_along_shared_edges() {
        // The inner square lies on two of the outer square's edges, and no
        // vertex or midpoint of either lies strictly inside the other.
        let outer = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)];
        let inner = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)];
        assert!(polygons_intersect(&outer, &inner));
        assert!(polygons_intersect(&inner, &outer));
    }

    #[test]
    fn test_intersect_abutting_along_part_of_an_edge_is_not_overlap() {
        let a = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)];
        let b = [(1.0, 2.0), (3.0, 2.0), (3.0, 5.0), (1.0, 5.0)];
        assert!(!polygons_intersect(&a, &b));
        assert!(!polygons_intersect(&b, &a));
    }

    #[test]
    fn test_intersect_crossing_squares() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(5.0, 5.0, 10.0);
        assert!(polygons_intersect(&a, &b));
    }

    #[test]
    fn test_intersect_separated() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(20.0, 0.0, 10.0);
        assert!(!polygons_intersect(&a, &b));
    }

    #[test]
    fn test_intersect_abutting_shared_edge_is_not_overlap() {
        // Squares sharing the edge x=10 abut but do not penetrate.
        let a = square(0.0, 0.0, 10.0);
        let b = square(10.0, 0.0, 10.0);
        assert!(!polygons_intersect(&a, &b));
    }

    #[test]
    fn test_intersect_fully_contained() {
        let a = square(0.0, 0.0, 10.0);
        let b = square(2.0, 2.0, 3.0);
        assert!(polygons_intersect(&a, &b));
        assert!(polygons_intersect(&b, &a)); // symmetric
    }

    #[test]
    fn test_intersect_collinear_strip_overlap() {
        // Two axis-aligned rectangles overlapping in the strip x∈[1,2]; the
        // vertical edges are collinear so no vertex is strictly interior — an
        // edge-midpoint sample is what reveals the overlap.
        let a = vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)];
        let b = vec![(1.0, 0.0), (3.0, 0.0), (3.0, 2.0), (1.0, 2.0)];
        assert!(polygons_intersect(&a, &b));
    }

    #[test]
    fn test_intersect_concave_notch_not_overlap() {
        // A square resting in the L's concave notch does NOT overlap it — but
        // SAT (convex-hull) *does* report overlap. This is the raison d'être of
        // polygons_intersect over polygons_overlap.
        let l = l_shape();
        let peg = square(1.2, 1.2, 0.5); // fully inside the notch, outside the L
        assert!(polygons_overlap(&l, &peg), "SAT over-reports (convex hull)");
        assert!(
            !polygons_intersect(&l, &peg),
            "exact test must not flag a part nested in the notch"
        );
        assert!(!polygons_intersect(&peg, &l));
    }

    #[test]
    fn test_intersect_concave_real_overlap() {
        // A square straddling the L's inner corner genuinely overlaps.
        let l = l_shape();
        let peg = square(0.5, 0.5, 1.0);
        assert!(polygons_intersect(&l, &peg));
    }

    #[test]
    fn test_intersect_degenerate() {
        let a = vec![(0.0, 0.0), (1.0, 0.0)]; // not a polygon
        let b = square(0.0, 0.0, 10.0);
        assert!(!polygons_intersect(&a, &b));
    }

    /// The overlap test with every pair of edges and vertices put to the exact
    /// predicates, none ruled out by its box first.
    fn intersect_without_boxes(a: &[(f64, f64)], b: &[(f64, f64)]) -> bool {
        let edges = |r: &[(f64, f64)]| -> Vec<_> {
            (0..r.len()).map(|i| (r[i], r[(i + 1) % r.len()])).collect()
        };
        let on = |p: (f64, f64), (s, e): ((f64, f64), (f64, f64))| {
            orient2d(s, e, p).is_collinear()
                && (s.0.min(e.0)..=s.0.max(e.0)).contains(&p.0)
                && (s.1.min(e.1)..=s.1.max(e.1)).contains(&p.1)
        };
        let straddles = |(s, e), (p, q)| {
            let (x, y) = (orient2d(s, e, p), orient2d(s, e, q));
            !x.is_collinear() && !y.is_collinear() && x.is_ccw() != y.is_ccw()
        };
        let crosses = |e, f| straddles(e, f) && straddles(f, e);
        let borders = |probe: &[(f64, f64)], target: &[(f64, f64)]| {
            let same_turn = signed_area2(probe).signum() == signed_area2(target).signum();
            edges(probe).into_iter().any(|(s, e)| {
                let d = (e.0 - s.0, e.1 - s.1);
                if d == (0.0, 0.0) {
                    return false;
                }
                let mut points: Vec<_> =
                    target.iter().copied().filter(|&v| on(v, (s, e))).collect();
                points.extend([s, e]);
                points.sort_by(|p, q| {
                    let along = |v: &(f64, f64)| (v.0 - s.0) * d.0 + (v.1 - s.1) * d.1;
                    along(p).total_cmp(&along(q))
                });
                points.dedup();
                points.windows(2).any(|w| {
                    if let Some((p, q)) = edges(target)
                        .into_iter()
                        .find(|&f| on(w[0], f) && on(w[1], f))
                    {
                        return (d.0 * (q.0 - p.0) + d.1 * (q.1 - p.1) > 0.0) == same_turn;
                    }
                    let mid = ((w[0].0 + w[1].0) * 0.5, (w[0].1 + w[1].1) * 0.5);
                    contains_point(target, mid) && !edges(target).into_iter().any(|f| on(mid, f))
                })
            })
        };
        edges(a)
            .into_iter()
            .any(|e| edges(b).into_iter().any(|f| crosses(e, f)))
            || borders(a, b)
            || borders(b, a)
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(4000))]

        /// Ruling edges out by their boxes changes no answer. Rings on a small
        /// grid touch at vertices and along edges all the time.
        #[test]
        fn prop_intersect_boxes_change_nothing(
            a in proptest::collection::vec((0i32..7, 0i32..7), 3..9),
            b in proptest::collection::vec((0i32..7, 0i32..7), 3..9),
            shift in (-3i32..8, -3i32..8),
        ) {
            let ring = |r: &[(i32, i32)], t: (i32, i32)| -> Vec<(f64, f64)> {
                r.iter().map(|p| (f64::from(p.0 + t.0), f64::from(p.1 + t.1))).collect()
            };
            let (a, b) = (ring(&a, (0, 0)), ring(&b, shift));
            proptest::prop_assert_eq!(polygons_intersect(&a, &b), intersect_without_boxes(&a, &b));
        }
    }

    proptest::proptest! {
        /// Overlap is a symmetric relation for any two polygons.
        #[test]
        fn prop_intersect_symmetric(
            ax in -5.0f64..5.0, ay in -5.0f64..5.0, asz in 0.5f64..5.0,
            bx in -5.0f64..5.0, by in -5.0f64..5.0, bsz in 0.5f64..5.0,
        ) {
            let a = square(ax, ay, asz);
            let b = square(bx, by, bsz);
            proptest::prop_assert_eq!(polygons_intersect(&a, &b), polygons_intersect(&b, &a));
        }

        /// Polygons pushed far apart never overlap.
        #[test]
        fn prop_intersect_far_apart_disjoint(sz in 0.5f64..5.0, gap in 100.0f64..200.0) {
            let a = square(0.0, 0.0, sz);
            let b = square(gap, 0.0, sz);
            proptest::prop_assert!(!polygons_intersect(&a, &b));
        }

        /// Boundary distance is symmetric, translation invariant and never
        /// more than the distance between any two vertices.
        #[test]
        fn prop_boundary_distance_metric(
            ax in -5.0f64..5.0, ay in -5.0f64..5.0, asz in 0.5f64..5.0,
            bx in -5.0f64..5.0, by in -5.0f64..5.0, bsz in 0.5f64..5.0,
            tx in -50.0f64..50.0, ty in -50.0f64..50.0,
        ) {
            let a = square(ax, ay, asz);
            let b = triangle(bx, by, bsz);
            let d = boundary_distance(&a, &b).expect("non-empty");
            let back = boundary_distance(&b, &a).expect("non-empty");
            proptest::prop_assert!((d - back).abs() < 1e-12);
            let shift = |p: &Vec<(f64, f64)>| p.iter().map(|&(x, y)| (x + tx, y + ty)).collect::<Vec<_>>();
            let moved = boundary_distance(&shift(&a), &shift(&b)).expect("non-empty");
            proptest::prop_assert!((d - moved).abs() < 1e-9);
            for &p in &a {
                for &q in &b {
                    let pq = ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt();
                    proptest::prop_assert!(d <= pq + 1e-12);
                }
            }
            // Overlapping interiors with crossing boundaries are at distance 0.
            if polygons_intersect(&a, &b) && d > 0.0 {
                // One holds the other without touching: the gap is the clearance.
                let inside = a.iter().all(|&p| contains_point(&b, p))
                    || b.iter().all(|&p| contains_point(&a, p));
                proptest::prop_assert!(inside);
            }
        }
    }

    // ---- boundary_distance ----

    #[test]
    fn boundary_distance_of_side_by_side_squares_is_the_gap() {
        let a = square(0.0, 0.0, 2.0);
        let b = square(3.0, 0.5, 2.0);
        assert!((boundary_distance(&a, &b).expect("non-empty") - 1.0).abs() < 1e-12);
    }

    #[test]
    fn boundary_distance_of_diagonal_squares_is_corner_to_corner() {
        let a = square(0.0, 0.0, 1.0);
        let b = square(4.0, 5.0, 1.0); // corners (1,1) and (4,5): 3-4-5
        assert!((boundary_distance(&a, &b).expect("non-empty") - 5.0).abs() < 1e-12);
    }

    #[test]
    fn boundary_distance_is_zero_when_touching_or_crossing() {
        let a = square(0.0, 0.0, 2.0);
        assert_eq!(boundary_distance(&a, &square(2.0, 0.0, 2.0)), Some(0.0));
        assert_eq!(boundary_distance(&a, &square(1.0, 1.0, 2.0)), Some(0.0));
    }

    #[test]
    fn boundary_distance_of_a_part_in_a_hole_is_the_clearance() {
        let hole = square(0.0, 0.0, 10.0);
        let part = square(4.0, 3.0, 2.0); // nearest wall: y = 0, 3 away
        assert!((boundary_distance(&part, &hole).expect("non-empty") - 3.0).abs() < 1e-12);
    }

    #[test]
    fn boundary_distance_measures_points_and_segments() {
        let point = [(0.0, 3.0)];
        let segment = [(-1.0, 0.0), (1.0, 0.0)];
        assert!((boundary_distance(&point, &segment).expect("non-empty") - 3.0).abs() < 1e-12);
        assert_eq!(boundary_distance(&[], &segment), None);
    }

    // ======================== 3D Collision Tests ========================

    fn box3d(x: f64, y: f64, z: f64, w: f64, d: f64, h: f64) -> AABB3 {
        AABB3::new(x, y, z, x + w, y + d, z + h)
    }

    #[test]
    fn test_aabb3_overlap_intersecting() {
        let a = box3d(0.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        let b = box3d(5.0, 5.0, 5.0, 10.0, 10.0, 10.0);
        assert!(aabb3_overlap(&a, &b));
    }

    #[test]
    fn test_aabb3_overlap_separated() {
        let a = box3d(0.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        let b = box3d(20.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        assert!(!aabb3_overlap(&a, &b));
    }

    #[test]
    fn test_aabb3_overlap_touching() {
        // Touching on one face — intersects returns true (boundary overlap)
        let a = box3d(0.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        let b = box3d(10.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        assert!(aabb3_overlap(&a, &b));
    }

    #[test]
    fn test_aabb3_overlap_with_tolerance() {
        let a = box3d(0.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        let b = box3d(10.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        // Touching: overlap = 0 on x-axis, not > tolerance
        assert!(!aabb3_overlap_with_tolerance(&a, &b, 1e-6));

        // Slightly overlapping
        let c = box3d(9.5, 0.0, 0.0, 10.0, 10.0, 10.0);
        assert!(aabb3_overlap_with_tolerance(&a, &c, 1e-6));
        // With large tolerance, not enough overlap
        assert!(!aabb3_overlap_with_tolerance(&a, &c, 1.0));
    }

    #[test]
    fn test_aabb3_within() {
        let outer = box3d(0.0, 0.0, 0.0, 20.0, 20.0, 20.0);
        let inner = box3d(5.0, 5.0, 5.0, 5.0, 5.0, 5.0);
        assert!(aabb3_within(&inner, &outer));
        assert!(!aabb3_within(&outer, &inner));
    }

    #[test]
    fn test_aabb3_within_with_margin() {
        let boundary = box3d(0.0, 0.0, 0.0, 20.0, 20.0, 20.0);
        let inner = box3d(2.0, 2.0, 2.0, 5.0, 5.0, 5.0);
        assert!(aabb3_within_with_margin(&inner, &boundary, 1.0));
        // With larger margin, inner is too close to boundary
        assert!(!aabb3_within_with_margin(&inner, &boundary, 3.0));
    }

    #[test]
    fn test_aabb3_overlap_z_separated() {
        // Overlap in x,y but separated in z
        let a = box3d(0.0, 0.0, 0.0, 10.0, 10.0, 10.0);
        let b = box3d(5.0, 5.0, 20.0, 10.0, 10.0, 10.0);
        assert!(!aabb3_overlap(&a, &b));
    }

    // ---- SAT collision: invariants ----
    //
    // The Separating Axis Theorem guarantees:
    //   - Separated polygons  → no collision
    //   - Overlapping polygons → collision
    //   - Fully contained     → collision
    //   - Boundary touching   → no collision (within tolerance 1e-6)
    //
    // Reference: Ericson (2005), Real-Time Collision Detection, Ch. 4.4

    #[test]
    fn test_sat_separated_no_collision() {
        // Two squares with a clear gap → never overlapping
        let a = square(0.0, 0.0, 5.0);
        let b = square(10.0, 0.0, 5.0); // gap of 5 units on x
        assert!(
            !polygons_overlap(&a, &b),
            "clearly separated polygons must not overlap"
        );
    }

    #[test]
    fn test_sat_overlapping_collision() {
        // Squares that share a 2×2 area
        let a = square(0.0, 0.0, 6.0);
        let b = square(4.0, 0.0, 6.0); // 2 units overlap in x
        assert!(
            polygons_overlap(&a, &b),
            "overlapping polygons must report collision"
        );
    }

    #[test]
    fn test_sat_fully_contained_collision() {
        // Small square fully inside large square
        let outer = square(0.0, 0.0, 10.0);
        let inner = square(3.0, 3.0, 3.0);
        assert!(
            polygons_overlap(&outer, &inner),
            "fully contained polygon must report collision"
        );
        // Symmetric
        assert!(
            polygons_overlap(&inner, &outer),
            "collision must be symmetric"
        );
    }

    #[test]
    fn test_sat_touching_boundary_no_collision() {
        // Squares that share only an edge (no area overlap)
        let a = square(0.0, 0.0, 5.0);
        let b = square(5.0, 0.0, 5.0); // touching at x=5
        assert!(
            !polygons_overlap(&a, &b),
            "boundary-touching polygons must not report collision (tolerance=1e-6)"
        );
    }

    #[test]
    fn test_sat_symmetry() {
        // polygons_overlap(A, B) == polygons_overlap(B, A)
        let a = square(0.0, 0.0, 7.0);
        let b = square(5.0, 3.0, 7.0);
        assert_eq!(
            polygons_overlap(&a, &b),
            polygons_overlap(&b, &a),
            "collision detection must be symmetric"
        );
    }

    #[test]
    fn test_sat_self_overlap() {
        // A polygon always overlaps with itself
        let a = square(0.0, 0.0, 5.0);
        assert!(polygons_overlap(&a, &a), "polygon must overlap with itself");
    }
}
