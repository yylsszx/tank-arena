//! Geometry: vectors, rectangles, raycasts, line-of-sight.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V2 {
    pub x: f32,
    pub y: f32,
}

impl V2 {
    pub const fn new(x: f32, y: f32) -> V2 {
        V2 { x, y }
    }
    pub fn len(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    pub fn dist(a: V2, b: V2) -> f32 {
        V2::new(a.x - b.x, a.y - b.y).len()
    }
}

/// Axis-aligned rectangle given by center + half extents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub cx: f32,
    pub cy: f32,
    pub hw: f32,
    pub hh: f32,
}

impl Rect {
    pub const fn new(cx: f32, cy: f32, hw: f32, hh: f32) -> Rect {
        Rect { cx, cy, hw, hh }
    }
    pub fn contains(&self, p: V2) -> bool {
        p.x >= self.cx - self.hw && p.x <= self.cx + self.hw && p.y >= self.cy - self.hh && p.y <= self.cy + self.hh
    }
    pub fn x0(&self) -> f32 {
        self.cx - self.hw
    }
    pub fn x1(&self) -> f32 {
        self.cx + self.hw
    }
    pub fn y0(&self) -> f32 {
        self.cy - self.hh
    }
    pub fn y1(&self) -> f32 {
        self.cy + self.hh
    }
    /// Shortest distance from a point to the rect boundary (0 if inside).
    pub fn dist_to_point(&self, p: V2) -> f32 {
        let dx = (p.x - self.cx).abs() - self.hw;
        let dy = (p.y - self.cy).abs() - self.hh;
        let ox = dx.max(0.0);
        let oy = dy.max(0.0);
        if ox == 0.0 && oy == 0.0 {
            return 0.0;
        }
        (ox * ox + oy * oy).sqrt()
    }
    /// Push a circle of radius `r` centered at `p` out of the rect.
    /// Returns the corrected position.
    pub fn pushout_circle(&self, p: V2, r: f32) -> V2 {
        let nx = (p.x - self.cx).abs() - self.hw;
        let ny = (p.y - self.cy).abs() - self.hh;
        if nx > r || ny > r || (nx.max(0.0).powi(2) + ny.max(0.0).powi(2)) > r * r {
            return p; // no overlap
        }
        // Overlap: push along the axis of least penetration.
        let pen_x = r - nx; // penetration needed on x
        let pen_y = r - ny;
        let mut q = p;
        if pen_x <= pen_y {
            let sign = if p.x < self.cx { -1.0 } else { 1.0 };
            q.x = self.cx + sign * (self.hw + r);
        } else {
            let sign = if p.y < self.cy { -1.0 } else { 1.0 };
            q.y = self.cy + sign * (self.hh + r);
        }
        q
    }
}

/// Ray vs axis-aligned rect (slab method). Ray origin `o`, direction `d` (unit).
/// Returns the smallest hit distance t > 1e-6, or None.
/// If the origin is inside the rect, returns Some(0.0).
pub fn ray_rect(o: V2, d: V2, r: &Rect) -> Option<f32> {
    let inv = |v: f32| if v.abs() < 1e-9 { f32::INFINITY } else { 1.0 / v };
    let idx = inv(d.x);
    let idy = inv(d.y);
    let mut t0 = ((if d.x >= 0.0 { r.x0() } else { r.x1() }) - o.x) * idx;
    let mut t1 = ((if d.x >= 0.0 { r.x1() } else { r.x0() }) - o.x) * idx;
    let ty0 = ((if d.y >= 0.0 { r.y0() } else { r.y1() }) - o.y) * idy;
    let ty1 = ((if d.y >= 0.0 { r.y1() } else { r.y0() }) - o.y) * idy;
    if t0 < ty0 {
        t0 = ty0;
    }
    if t1 > ty1 {
        t1 = ty1;
    }
    if t0 > t1 {
        return None;
    }
    if t1 < 0.0 {
        return None;
    }
    let t = if t0 > 0.0 { t0 } else { 0.0 };
    Some(t)
}

/// Ray vs circle. Returns smallest hit distance t > 1e-6, or None.
pub fn ray_circle(o: V2, d: V2, c: V2, radius: f32) -> Option<f32> {
    let ex = o.x - c.x;
    let ey = o.y - c.y;
    let b = ex * d.x + ey * d.y;
    let cc = ex * ex + ey * ey - radius * radius;
    let disc = b * b - cc;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let t1 = -b - sq;
    let t2 = -b + sq;
    if t1 > 1e-6 {
        Some(t1)
    } else if t2 > 1e-6 {
        Some(0.0) // origin inside the circle
    } else {
        None
    }
}

/// Is the segment a→b blocked by any of the rects?
pub fn los_blocked(a: V2, b: V2, rects: &[Rect]) -> bool {
    let d = V2::new(b.x - a.x, b.y - a.y);
    let len = d.len();
    if len < 1e-6 {
        return false;
    }
    let d = V2::new(d.x / len, d.y / len);
    for r in rects {
        if let Some(t) = ray_rect(a, d, r) {
            if t < len {
                return true;
            }
        }
    }
    false
}

pub fn wrap_angle(a: f32) -> f32 {
    let mut a = a % core::f32::consts::TAU;
    if a > core::f32::consts::PI {
        a -= core::f32::consts::TAU;
    } else if a < -core::f32::consts::PI {
        a += core::f32::consts::TAU;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_rect_basic() {
        let r = Rect::new(50.0, 50.0, 5.0, 5.0);
        // From the left, straight at it
        let t = ray_rect(V2::new(30.0, 50.0), V2::new(1.0, 0.0), &r).unwrap();
        assert!((t - 15.0).abs() < 1e-4, "t={t}");
        // Parallel ray above, misses
        assert_eq!(ray_rect(V2::new(30.0, 58.0), V2::new(1.0, 0.0), &r), None);
        // Ray away
        assert_eq!(ray_rect(V2::new(30.0, 50.0), V2::new(-1.0, 0.0), &r), None);
        // Inside
        let t = ray_rect(V2::new(50.0, 50.0), V2::new(1.0, 0.0), &r).unwrap();
        assert_eq!(t, 0.0);
    }

    #[test]
    fn ray_circle_basic() {
        let t = ray_circle(V2::new(0.0, 0.0), V2::new(1.0, 0.0), V2::new(10.0, 0.0), 2.0).unwrap();
        assert!((t - 8.0).abs() < 1e-4);
        assert_eq!(ray_circle(V2::new(0.0, 0.0), V2::new(1.0, 0.0), V2::new(10.0, 5.0), 2.0), None);
    }

    #[test]
    fn los_blocked_works() {
        let rects = [Rect::new(50.0, 50.0, 5.0, 5.0)];
        assert!(los_blocked(V2::new(20.0, 50.0), V2::new(80.0, 50.0), &rects));
        assert!(!los_blocked(V2::new(20.0, 20.0), V2::new(80.0, 20.0), &rects));
    }

    #[test]
    fn pushout_and_dist() {
        let r = Rect::new(50.0, 50.0, 5.0, 5.0);
        let q = r.pushout_circle(V2::new(47.5, 50.0), 2.2);
        assert!((q.x - 42.8).abs() < 1e-3, "{q:?}");
        assert!((r.dist_to_point(V2::new(40.0, 50.0)) - 5.0).abs() < 1e-4);
        assert_eq!(r.dist_to_point(V2::new(50.0, 50.0)), 0.0);
    }

    #[test]
    fn wrap() {
        assert!((wrap_angle(core::f32::consts::PI + 0.1) - (-core::f32::consts::PI + 0.1)).abs() < 1e-5);
        assert!((wrap_angle(-core::f32::consts::PI - 0.2) - (core::f32::consts::PI - 0.2)).abs() < 1e-5);
        assert!((wrap_angle(0.3) - 0.3).abs() < 1e-6);
        assert!((wrap_angle(0.3 + core::f32::consts::TAU) - 0.3).abs() < 1e-6);
    }
}
