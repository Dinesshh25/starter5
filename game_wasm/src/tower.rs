pub const EPS: f64 = 1e-6;

pub type Mat2 = [[f64; 2]; 2];
pub type Vec3 = [f64; 3];

/// PROGRAM 8 (Minggu 10): Periksa syarat subruang pada sampel.
///
/// `in_set` adalah aturan keanggotaan himpunan bagian dari R^3.
/// Kembalikan `true` hanya jika ketiga syarat terpenuhi pada sampel:
/// 1. vektor nol anggota himpunan,
/// 2. untuk setiap pasangan sampel yang anggota, u + v juga anggota,
/// 3. untuk setiap skalar dan sampel yang anggota, k * u juga anggota.
///
/// Sampel yang bukan anggota diabaikan. Skalar `NaN` atau ±∞ membuat hasil `false`.
/// Hasil `true` hanya berlaku untuk sampel yang diperiksa.
pub fn is_subspace_under_samples(
    in_set: impl Fn(Vec3) -> bool,
    samples: &[Vec3],
    scalars: &[f64],
) -> bool {
    if !in_set([0.0; 3]) || scalars.iter().any(|k| !k.is_finite()) {
        return false;
    }
    let members: Vec<Vec3> = samples.iter().copied().filter(|v| in_set(*v)).collect();
    for (i, u) in members.iter().enumerate() {
        for v in &members[i..] {
            if !in_set(std::array::from_fn(|j| u[j] + v[j])) {
                return false;
            }
        }
        for &k in scalars {
            if !in_set(u.map(|x| k * x)) {
                return false;
            }
        }
    }
    true
}

/// PROGRAM 10 (Minggu 12): Ortogonalisasi dan normalisasi Gram-Schmidt di R^3.
///
/// Kembalikan `[e1, e2, e3]` yang ortonormal dan menjangkau ruang yang sama
/// dengan vektor input, dengan `e1` sejajar `v1` dan `span(e1, e2) = span(v1, v2)`.
/// Tanda tiap vektor basis bebas.
/// Kembalikan `None` jika ada residual yang normanya <= EPS atau ada masukan
/// yang tidak berhingga.
pub fn gram_schmidt_3d(v1: Vec3, v2: Vec3, v3: Vec3) -> Option<[Vec3; 3]> {
    let mut basis = [[0.0; 3]; 3];
    for (i, vector) in [v1, v2, v3].into_iter().enumerate() {
        if vector.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let scale = vector.iter().fold(0.0_f64, |max, x| max.max(x.abs()));
        if scale == 0.0 {
            return None;
        }
        let mut residual = vector.map(|x| x / scale);
        for axis in &basis[..i] {
            let projection: f64 = residual.iter().zip(axis).map(|(x, e)| x * e).sum();
            for j in 0..3 {
                residual[j] -= projection * axis[j];
            }
        }
        let norm = residual[0].hypot(residual[1]).hypot(residual[2]);
        if norm <= EPS / scale {
            return None;
        }
        basis[i] = residual.map(|x| x / norm);
    }
    Some(basis)
}

/// PROGRAM 11 (Minggu 13): Transformasi linear pada vektor, T(v) = A v.
///
/// `col0` dan `col1` adalah kolom pertama dan kedua dari A.
pub fn apply_linear_transform(col0: [f64; 2], col1: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    std::array::from_fn(|i| col0[i] * v[0] + col1[i] * v[1])
}

/// Transformasi linear T(M) = A M B dengan penyimpanan per baris.
pub fn apply_matrix_operator(a: Mat2, m: Mat2, b: Mat2) -> Mat2 {
    fn multiply(left: Mat2, right: Mat2) -> Mat2 {
        left.map(|row| std::array::from_fn(|j| row[0] * right[0][j] + row[1] * right[1][j]))
    }
    multiply(multiply(a, m), b)
}

/// MINGGU 14: Nilai eigen matriks 2 x 2 dari persamaan karakteristik.
///
/// `det(A - lambda I) = lambda^2 - tr(A) lambda + det(A) = 0`.
/// Kembalikan `Some((kecil, besar))` terurut menaik. Diskriminan dalam toleransi
/// EPS dianggap nol. Kembalikan `None` jika nilai eigen kompleks atau masukan tak hingga.
pub fn eigenvalues_2x2(a: Mat2) -> Option<(f64, f64)> {
    if !a.iter().flatten().all(|x| x.is_finite()) {
        return None;
    }
    let tr = a[0][0] + a[1][1];
    // (a00 - a11)^2 + 4*a01*a10 sama dengan tr^2 - 4*det namun lebih stabil.
    let diff = a[0][0] - a[1][1];
    let disc = diff * diff + 4.0 * a[0][1] * a[1][0];
    if !tr.is_finite() || !disc.is_finite() || disc < -EPS {
        return None;
    }
    if disc <= EPS {
        let root = 0.5 * tr;
        Some((root, root))
    } else {
        let s = disc.sqrt();
        Some((0.5 * (tr - s), 0.5 * (tr + s)))
    }
}

/// MINGGU 14: Satu vektor basis ruang eigen untuk `lambda`, yaitu penyelesaian
/// tak nol dari `(A - lambda I) x = 0`.
///
/// Kembalikan `None` jika `lambda` bukan nilai eigen dari A.
/// Kelipatan skalar tak nol dari vektor eigen juga merupakan jawaban yang benar.
pub fn eigenspace_basis_2x2(a: Mat2, lambda: f64) -> Option<[f64; 2]> {
    if !a.iter().flatten().all(|x| x.is_finite()) || !lambda.is_finite() {
        return None;
    }
    let (b00, b01) = (a[0][0] - lambda, a[0][1]);
    let (b10, b11) = (a[1][0], a[1][1] - lambda);
    let (n0, n1) = (b00 * b00 + b01 * b01, b10 * b10 + b11 * b11);
    if n0 <= EPS * EPS && n1 <= EPS * EPS {
        return Some([1.0, 0.0]);
    }
    // Ambil baris bernorma lebih besar lalu bentuk vektor ortogonalnya.
    let (r0, r1) = if n0 >= n1 { (b00, b01) } else { (b10, b11) };
    let v = [-r1, r0];
    verify_eigenvector(a, lambda, v, EPS).then_some(v)
}

/// MINGGU 14: Periksa apakah `v` bukan nol adalah vektor eigen untuk `lambda`.
///
/// Syaratnya `||v|| > EPS` dan `||A v - lambda v|| <= tol * ||v||`.
/// Di atas ambang norma tersebut, toleransi residu bersifat relatif terhadap
/// skala vektor. Kembalikan `false` jika ada masukan yang tidak berhingga
/// atau jika `tol < 0`.
pub fn verify_eigenvector(a: Mat2, lambda: f64, v: [f64; 2], tol: f64) -> bool {
    if !a.iter().flatten().all(|x| x.is_finite())
        || !lambda.is_finite()
        || !v.iter().all(|x| x.is_finite())
        || !tol.is_finite()
        || tol < 0.0
    {
        return false;
    }
    let scale = v[0].abs().max(v[1].abs());
    if scale == 0.0 {
        return false;
    }
    // Skalakan v agar tidak overflow pada vektor besar (mis. 4e307).
    let u = [v[0] / scale, v[1] / scale];
    let norm_u = u[0].hypot(u[1]);
    if scale * norm_u <= EPS {
        return false;
    }
    let r0 = (a[0][0] - lambda) * u[0] + a[0][1] * u[1];
    let r1 = a[1][0] * u[0] + (a[1][1] - lambda) * u[1];
    r0.hypot(r1) <= tol * norm_u
}

#[cfg(test)]
mod tests;
