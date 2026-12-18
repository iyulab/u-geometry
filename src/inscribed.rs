//! Largest inscribed circles of a polygon.
//!
//! The *pole of inaccessibility* of a polygon is the interior point farthest
//! from its boundary; together with that distance it is the largest circle
//! that fits inside. [`pole_of_inaccessibility`] finds it, and
//! [`inscribed_circles`] continues from there: each further circle is the
//! largest one that fits inside the polygon without entering the circles
//! already found. A handful of such circles is a compact stand-in for a
//! shape -- for placing a label, for a quick clearance estimate, or for
//! measuring how deeply two shapes intrude into each other by comparing
//! circles instead of edges.
//!
//! Polygons are an exterior ring plus optional hole rings, as slices of
//! `(f64, f64)`. Rings may wind either way and are closed implicitly.
//!
//! # References
//!
//! - Garcia-Castellanos & Lombardo (2007), "Poles of inaccessibility: a
//!   calculation algorithm for the remotest places on Earth", Scottish
//!   Geographical Journal 123(3)
//! - Agafonkin (2016), "A new algorithm for finding a visual center of a
//!   polygon" (polylabel) -- the quadtree search with a priority queue used here
//! - Gardeyn, Vanden Berghe & Wauters (2025), "An open-source heuristic to
//!   reboot 2D nesting research", arXiv:2509.13329 -- a set of inscribed
//!   circles as a surrogate for a shape

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::collision::point_segment_distance;
use crate::polygon::{centroid, contains_point};

/// A circle lying inside a polygon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InscribedCircle {
    /// Center of the circle.
    pub center: (f64, f64),
    /// Radius: the distance from the center to the nearest obstacle (the
    /// polygon's boundary, or an earlier circle).
    pub radius: f64,
}

/// The search does not refine below this fraction of the polygon's larger
/// bounding-box side. Where the farthest points form a ridge rather than a
/// single point (the midline of a rectangle), no cell along the ridge can be
/// dropped before it is as small as the precision, so the work grows with
/// `size / precision`; this floor keeps a careless `precision` from turning
/// into millions of cells.
pub const MIN_RELATIVE_PRECISION: f64 = 1e-6;

/// Finds the largest circle that fits inside a polygon.
///
/// Returns the pole of inaccessibility (the interior point farthest from the
/// exterior ring and every hole) and its distance to the boundary. The radius
/// found is within `precision` of the largest possible one. A `precision`
/// below [`MIN_RELATIVE_PRECISION`] times the larger side of the bounding box
/// is raised to it.
///
/// Returns `None` when the polygon has no interior to speak of (fewer than
/// three vertices, zero area, a non-finite coordinate) or `precision` is not a
/// positive finite number.
///
/// # Algorithm
/// Quadtree refinement with a priority queue (Agafonkin 2016). The signed
/// distance to the boundary is 1-Lipschitz, so a square cell of half-size `h`
/// whose center is at distance `d` holds no point farther than `d + h * sqrt(2)`.
/// Cells are split in order of that bound and dropped once it cannot beat the
/// best center found by more than `precision`.
///
/// # Complexity
/// O(k * n) for n vertices and k cells examined. k grows with
/// `log(size / precision)` when one point is farthest (a triangle) and with
/// `size / precision` when a whole ridge is (a rectangle's midline) -- ask
/// for the precision the use needs, not the smallest number available.
///
/// # Example
/// ```
/// use u_geometry::inscribed::pole_of_inaccessibility;
///
/// let rectangle = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)];
/// let circle = pole_of_inaccessibility(&rectangle, &[], 1e-6).expect("has an interior");
/// assert!((circle.radius - 1.0).abs() < 1e-6);
/// assert!((circle.center.1 - 1.0).abs() < 1e-3);
/// ```
pub fn pole_of_inaccessibility(
    exterior: &[(f64, f64)],
    holes: &[&[(f64, f64)]],
    precision: f64,
) -> Option<InscribedCircle> {
    let domain = Domain::new(exterior, holes, precision)?;
    domain.largest_circle(&[])
}

/// Finds up to `max_circles` circles inside a polygon, largest first, with
/// pairwise disjoint interiors.
///
/// The first is the [`pole_of_inaccessibility`]; each next one is the largest
/// circle that fits inside the polygon and outside all the circles before it.
/// The list ends early when no room wider than `precision` is left. Each
/// radius is within `precision` of the largest possible at its step, so radii
/// do not increase along the list by more than `precision`.
///
/// Returns an empty list in the cases where [`pole_of_inaccessibility`]
/// returns `None`, and when `max_circles` is 0.
///
/// # Complexity
/// O(m * k * (n + m)) for m circles, n vertices and k cells examined per circle.
///
/// # Example
/// ```
/// use u_geometry::inscribed::inscribed_circles;
///
/// let rectangle = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)];
/// let circles = inscribed_circles(&rectangle, &[], 3, 1e-6);
/// assert_eq!(circles.len(), 3);
/// assert!((circles[0].radius - 1.0).abs() < 1e-6);
/// assert!(circles[1].radius <= circles[0].radius + 1e-6);
/// ```
pub fn inscribed_circles(
    exterior: &[(f64, f64)],
    holes: &[&[(f64, f64)]],
    max_circles: usize,
    precision: f64,
) -> Vec<InscribedCircle> {
    let Some(domain) = Domain::new(exterior, holes, precision) else {
        return Vec::new();
    };
    let mut circles: Vec<InscribedCircle> = Vec::new();
    while circles.len() < max_circles {
        match domain.largest_circle(&circles) {
            Some(circle) if circle.radius > domain.precision => circles.push(circle),
            _ => break,
        }
    }
    circles
}

/// A validated polygon with its bounding box and the precision the search uses.
struct Domain<'a> {
    exterior: &'a [(f64, f64)],
    holes: &'a [&'a [(f64, f64)]],
    min: (f64, f64),
    max: (f64, f64),
    precision: f64,
}

impl<'a> Domain<'a> {
    fn new(
        exterior: &'a [(f64, f64)],
        holes: &'a [&'a [(f64, f64)]],
        precision: f64,
    ) -> Option<Self> {
        if exterior.len() < 3 || !precision.is_finite() || precision <= 0.0 {
            return None;
        }
        let finite = |ring: &[(f64, f64)]| ring.iter().all(|p| p.0.is_finite() && p.1.is_finite());
        if !finite(exterior) || !holes.iter().all(|hole| finite(hole)) {
            return None;
        }
        let mut min = exterior[0];
        let mut max = exterior[0];
        for &(x, y) in exterior {
            min = (min.0.min(x), min.1.min(y));
            max = (max.0.max(x), max.1.max(y));
        }
        let (width, height) = (max.0 - min.0, max.1 - min.1);
        if !(width > 0.0 && height > 0.0 && width.is_finite() && height.is_finite()) {
            return None;
        }
        let precision = precision.max(width.max(height) * MIN_RELATIVE_PRECISION);
        Some(Self {
            exterior,
            holes,
            min,
            max,
            precision,
        })
    }

    /// Distance from `p` to the nearest obstacle -- the boundary or one of
    /// `taken` -- positive where `p` is free, negative inside an obstacle.
    /// 1-Lipschitz in `p`, as a minimum of 1-Lipschitz functions.
    fn clearance(&self, p: (f64, f64), taken: &[InscribedCircle]) -> f64 {
        let mut boundary = ring_distance(self.exterior, p);
        let mut inside = contains_point(self.exterior, p);
        for hole in self.holes {
            if hole.len() < 2 {
                continue;
            }
            boundary = boundary.min(ring_distance(hole, p));
            inside = inside && !contains_point(hole, p);
        }
        let mut clearance = if inside { boundary } else { -boundary };
        for circle in taken {
            let gap = (p.0 - circle.center.0).hypot(p.1 - circle.center.1) - circle.radius;
            clearance = clearance.min(gap);
        }
        clearance
    }

    /// The largest circle inside the polygon and outside `taken`, or `None`
    /// when no point has positive clearance.
    fn largest_circle(&self, taken: &[InscribedCircle]) -> Option<InscribedCircle> {
        let (width, height) = (self.max.0 - self.min.0, self.max.1 - self.min.1);
        let cell_size = width.min(height);
        let half = cell_size / 2.0;

        let cell = |center: (f64, f64), half: f64| Cell {
            center,
            half,
            clearance: self.clearance(center, taken),
        };

        // Two cheap first guesses, so the queue starts with a bound to beat.
        let mut best = cell((self.min.0 + width / 2.0, self.min.1 + height / 2.0), 0.0);
        if let Some(c) = centroid(self.exterior) {
            let guess = cell(c, 0.0);
            if guess.clearance > best.clearance {
                best = guess;
            }
        }

        let mut queue = BinaryHeap::new();
        let mut x = self.min.0;
        while x < self.max.0 {
            let mut y = self.min.1;
            while y < self.max.1 {
                queue.push(cell((x + half, y + half), half));
                y += cell_size;
            }
            x += cell_size;
        }

        while let Some(current) = queue.pop() {
            if current.clearance > best.clearance {
                best = current;
            }
            // The queue is ordered by bound: once the head cannot beat the
            // best by more than the precision, nothing behind it can.
            if current.bound() - best.clearance <= self.precision {
                break;
            }
            let h = current.half / 2.0;
            for (dx, dy) in [(-h, -h), (h, -h), (-h, h), (h, h)] {
                let child = cell((current.center.0 + dx, current.center.1 + dy), h);
                if child.bound() - best.clearance > self.precision {
                    queue.push(child);
                } else if child.clearance > best.clearance {
                    best = child;
                }
            }
        }

        (best.clearance > 0.0).then_some(InscribedCircle {
            center: best.center,
            radius: best.clearance,
        })
    }
}

/// A square search cell: its center, half its side, and the clearance there.
#[derive(Debug, Clone, Copy)]
struct Cell {
    center: (f64, f64),
    half: f64,
    clearance: f64,
}

impl Cell {
    /// No point of the cell has more clearance than this.
    fn bound(&self) -> f64 {
        self.clearance + self.half * std::f64::consts::SQRT_2
    }
}

impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Cell {}

impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cell {
    /// By bound, then by position, so the order of equal bounds -- and with it
    /// the circle returned -- does not depend on the queue's internals.
    fn cmp(&self, other: &Self) -> Ordering {
        self.bound()
            .total_cmp(&other.bound())
            .then_with(|| other.center.0.total_cmp(&self.center.0))
            .then_with(|| other.center.1.total_cmp(&self.center.1))
    }
}

/// Distance from `p` to the nearest point of a closed ring.
fn ring_distance(ring: &[(f64, f64)], p: (f64, f64)) -> f64 {
    let n = ring.len();
    (0..n)
        .map(|i| point_segment_distance(p, ring[i], ring[(i + 1) % n]))
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const RECTANGLE: [(f64, f64); 4] = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)];
    const SQUARE: [(f64, f64); 4] = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
    const SQUARE_HOLE: [(f64, f64); 4] = [(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)];

    /// Clearance computed without the code under test's helpers: the nearest
    /// boundary point by projecting onto every edge.
    fn boundary_distance(rings: &[&[(f64, f64)]], p: (f64, f64)) -> f64 {
        let mut nearest = f64::INFINITY;
        for ring in rings {
            for i in 0..ring.len() {
                let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                let (ex, ey) = (b.0 - a.0, b.1 - a.1);
                let len_sq = ex * ex + ey * ey;
                let t = if len_sq == 0.0 {
                    0.0
                } else {
                    (((p.0 - a.0) * ex + (p.1 - a.1) * ey) / len_sq).clamp(0.0, 1.0)
                };
                let (qx, qy) = (a.0 + t * ex, a.1 + t * ey);
                nearest = nearest.min((p.0 - qx).hypot(p.1 - qy));
            }
        }
        nearest
    }

    #[test]
    fn rectangle_holds_a_circle_of_half_its_short_side() {
        let circle = pole_of_inaccessibility(&RECTANGLE, &[], 1e-4).expect("has an interior");
        assert!(
            (circle.radius - 1.0).abs() <= 1e-4,
            "radius {}",
            circle.radius
        );
        assert!((circle.center.1 - 1.0).abs() <= 1e-4);
        assert!(circle.center.0 >= 1.0 - 1e-4 && circle.center.0 <= 3.0 + 1e-4);
    }

    #[test]
    fn triangle_pole_is_its_incircle() {
        // 3-4-5 right triangle: inradius (3 + 4 - 5) / 2 = 1, incenter (1, 1).
        let triangle = [(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)];
        let circle = pole_of_inaccessibility(&triangle, &[], 1e-5).expect("has an interior");
        assert!((circle.radius - 1.0).abs() <= 1e-5);
        assert!((circle.center.0 - 1.0).abs() <= 1e-4 && (circle.center.1 - 1.0).abs() <= 1e-4);
    }

    #[test]
    fn hole_pushes_the_pole_into_a_corner() {
        // Between the walls and the hole the band is 3 wide (radius 1.5); a
        // corner fits more: a circle touching both walls and the hole's
        // corner has (3 - r) * sqrt(2) = r.
        let expected = 3.0 * std::f64::consts::SQRT_2 / (1.0 + std::f64::consts::SQRT_2);
        let circle =
            pole_of_inaccessibility(&SQUARE, &[&SQUARE_HOLE], 1e-5).expect("has an interior");
        assert!(
            (circle.radius - expected).abs() <= 1e-5,
            "radius {}",
            circle.radius
        );
        assert!(!contains_point(&SQUARE_HOLE, circle.center));
    }

    #[test]
    fn winding_direction_does_not_matter() {
        let mut clockwise = RECTANGLE;
        clockwise.reverse();
        let a = pole_of_inaccessibility(&RECTANGLE, &[], 1e-4).expect("has an interior");
        let b = pole_of_inaccessibility(&clockwise, &[], 1e-4).expect("has an interior");
        assert!((a.radius - b.radius).abs() <= 1e-4);
    }

    #[test]
    fn concave_shape_keeps_the_circle_inside() {
        // A "U": the pole cannot sit in the notch.
        let u_shape = [
            (0.0, 0.0),
            (6.0, 0.0),
            (6.0, 6.0),
            (4.0, 6.0),
            (4.0, 2.0),
            (2.0, 2.0),
            (2.0, 6.0),
            (0.0, 6.0),
        ];
        let circle = pole_of_inaccessibility(&u_shape, &[], 1e-5).expect("has an interior");
        assert!(contains_point(&u_shape, circle.center));
        // The arms and the base are 2 wide; where an arm meets the base a
        // circle touching two outer walls and the notch corner (2, 2) fits:
        // (2 - r) * sqrt(2) = r.
        let expected = 2.0 * std::f64::consts::SQRT_2 / (1.0 + std::f64::consts::SQRT_2);
        assert!(
            (circle.radius - expected).abs() <= 1e-5,
            "radius {}",
            circle.radius
        );
    }

    #[test]
    fn refuses_what_has_no_interior() {
        assert_eq!(pole_of_inaccessibility(&[], &[], 0.1), None);
        assert_eq!(
            pole_of_inaccessibility(&[(0.0, 0.0), (1.0, 1.0)], &[], 0.1),
            None
        );
        let collinear = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)];
        assert_eq!(pole_of_inaccessibility(&collinear, &[], 0.1), None);
        let slanted = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)];
        assert_eq!(pole_of_inaccessibility(&slanted, &[], 1e-6), None);
        let not_finite = [(0.0, 0.0), (f64::NAN, 0.0), (1.0, 1.0)];
        assert_eq!(pole_of_inaccessibility(&not_finite, &[], 0.1), None);
        for precision in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(pole_of_inaccessibility(&RECTANGLE, &[], precision), None);
        }
        assert!(inscribed_circles(&collinear, &[], 4, 0.1).is_empty());
        assert!(inscribed_circles(&RECTANGLE, &[], 0, 0.1).is_empty());
    }

    #[test]
    fn a_tiny_precision_is_raised_to_the_floor() {
        let circle = pole_of_inaccessibility(&RECTANGLE, &[], 1e-300).expect("has an interior");
        assert!((circle.radius - 1.0).abs() <= 4.0 * MIN_RELATIVE_PRECISION);
    }

    #[test]
    fn circles_come_largest_first_and_apart() {
        let circles = inscribed_circles(&RECTANGLE, &[], 6, 1e-4);
        assert_eq!(circles.len(), 6);
        assert!((circles[0].radius - 1.0).abs() <= 1e-4);
        for pair in circles.windows(2) {
            assert!(pair[1].radius <= pair[0].radius + 1e-4);
        }
        for (i, a) in circles.iter().enumerate() {
            assert!(contains_point(&RECTANGLE, a.center));
            assert!(a.radius <= boundary_distance(&[&RECTANGLE], a.center) + 1e-12);
            for b in &circles[i + 1..] {
                let apart = (a.center.0 - b.center.0).hypot(a.center.1 - b.center.1);
                assert!(apart >= a.radius + b.radius - 1e-9, "circles intrude");
            }
        }
    }

    #[test]
    fn circles_stop_when_no_room_is_left() {
        // With a coarse precision the list ends before the request is filled.
        let circles = inscribed_circles(&RECTANGLE, &[], 10_000, 0.25);
        assert!(!circles.is_empty() && circles.len() < 10_000);
        assert!(circles.iter().all(|c| c.radius > 0.25));
    }

    /// A star-shaped polygon around the origin: simple by construction.
    fn star_polygon() -> impl Strategy<Value = Vec<(f64, f64)>> {
        prop::collection::vec(0.5f64..4.0, 5..12).prop_map(|radii| {
            let n = radii.len() as f64;
            radii
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let angle = std::f64::consts::TAU * i as f64 / n;
                    (r * angle.cos(), r * angle.sin())
                })
                .collect()
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// The circle lies inside, and no sampled interior point is farther
        /// from the boundary than its radius plus the precision.
        #[test]
        fn pole_is_inside_and_no_sample_beats_it(polygon in star_polygon()) {
            let precision = 1e-4;
            let circle = pole_of_inaccessibility(&polygon, &[], precision)
                .expect("a star-shaped polygon has an interior");
            prop_assert!(contains_point(&polygon, circle.center));
            let clearance = boundary_distance(&[&polygon], circle.center);
            prop_assert!((circle.radius - clearance).abs() <= 1e-12);

            let steps = 48;
            for i in 0..=steps {
                for j in 0..=steps {
                    let p = (
                        -4.0 + 8.0 * f64::from(i) / f64::from(steps),
                        -4.0 + 8.0 * f64::from(j) / f64::from(steps),
                    );
                    if contains_point(&polygon, p) {
                        let d = boundary_distance(&[&polygon], p);
                        prop_assert!(
                            d <= circle.radius + precision + 1e-12,
                            "sample {p:?} has clearance {d}, pole radius {}", circle.radius
                        );
                    }
                }
            }
        }

        /// Scaling the polygon and the precision by a power of two scales the
        /// answer exactly: the search has no absolute length in it.
        #[test]
        fn scaling_by_a_power_of_two_scales_the_circle(
            polygon in star_polygon(),
            exponent in -20i32..20,
        ) {
            let factor = 2f64.powi(exponent);
            let scaled: Vec<(f64, f64)> = polygon.iter().map(|p| (p.0 * factor, p.1 * factor)).collect();
            let a = pole_of_inaccessibility(&polygon, &[], 1e-3).expect("has an interior");
            let b = pole_of_inaccessibility(&scaled, &[], 1e-3 * factor).expect("has an interior");
            prop_assert_eq!(b.radius, a.radius * factor);
            prop_assert_eq!(b.center, (a.center.0 * factor, a.center.1 * factor));
        }

        /// Every circle of the set is inside, clear of the others, and no
        /// larger than the one before it (up to the precision).
        #[test]
        fn circle_set_is_inside_disjoint_and_ordered(polygon in star_polygon(), count in 1usize..8) {
            let precision = 1e-4;
            let circles = inscribed_circles(&polygon, &[], count, precision);
            prop_assert!(!circles.is_empty() && circles.len() <= count);
            let pole = pole_of_inaccessibility(&polygon, &[], precision).expect("has an interior");
            prop_assert_eq!(circles[0], pole);
            for (i, a) in circles.iter().enumerate() {
                prop_assert!(contains_point(&polygon, a.center));
                prop_assert!(a.radius <= boundary_distance(&[&polygon], a.center) + 1e-12);
                if i > 0 {
                    prop_assert!(a.radius <= circles[i - 1].radius + precision);
                }
                for b in &circles[i + 1..] {
                    let apart = (a.center.0 - b.center.0).hypot(a.center.1 - b.center.1);
                    prop_assert!(apart >= a.radius + b.radius - 1e-9);
                }
            }
        }
    }
}
