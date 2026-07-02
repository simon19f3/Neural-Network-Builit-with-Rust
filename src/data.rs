//! Minimal hand-rolled CSV loading + preprocessing utilities for the
//! UCI "Breast Cancer Wisconsin (Diagnostic)" dataset (WDBC).
//!
//! No CSV/dataframe crates used — this is a small dedicated parser for
//! the dataset's known shape: a header row, then rows of
//! `id, diagnosis(M/B), 30 numeric feature columns`.
//!
//! The dataset source can be either a local file path or an HTTP(S) URL.
//! URLs are downloaded once and cached under `data/` so subsequent runs
//! don't hit the network again.

use crate::matrix::Matrix;
use rand::seq::SliceRandom;
use rand::thread_rng;
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::Path;

pub struct Dataset {
    /// Standardized features, shape (n_features, n_samples)
    pub inputs: Matrix,
    /// Labels (1.0 = malignant, 0.0 = benign), shape (1, n_samples)
    pub targets: Matrix,
}

pub struct TrainTestSplit {
    pub train: Dataset,
    pub test: Dataset,
}

// ============================================================
// Remote dataset support
// ============================================================

/// Returns true if `source` looks like an HTTP(S) URL rather than a local path.
fn is_url(source: &str) -> bool {
    source.starts_with("http://") || source.starts_with("https://")
}

/// Derives a stable local cache filename for a given URL, placed under `data/`.
/// Prefers the URL's final path segment (e.g. "wdbc.csv") if it looks like a
/// real filename; otherwise falls back to a hash of the URL.
fn cache_path_for_url(url: &str) -> String {
    let candidate = url
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty() && s.contains('.'))
        .map(|s| s.to_string());

    let filename = candidate.unwrap_or_else(|| {
        let mut hasher = DefaultHasher::new();
        url.hash(&mut hasher);
        format!("dataset_{:x}.csv", hasher.finish())
    });

    format!("data/{}", filename)
}

/// Downloads `url` and returns the response body as a String.
/// Fails loudly with a descriptive panic on network errors, non-2xx
/// responses, or non-UTF8 bodies — matching this module's existing
/// "fail fast with context" convention.
fn download_text(url: &str) -> String {
    let response = ureq::get(url)
        .call()
        .unwrap_or_else(|e| panic!("Failed to fetch dataset from '{}': {}", url, e));

    response
        .into_string()
        .unwrap_or_else(|e| panic!("Failed to read response body from '{}' as UTF-8: {}", url, e))
}

/// Ensures `source` is available as a local file, downloading and caching
/// it under `data/` first if it's a URL. Returns the local path to read from.
/// If a cached copy already exists, the network is skipped entirely.
fn resolve_source(source: &str) -> String {
    if !is_url(source) {
        return source.to_string();
    }

    let cache_path = cache_path_for_url(source);

    if Path::new(&cache_path).exists() {
        println!("Using cached dataset at '{}'", cache_path);
        return cache_path;
    }

    println!("Downloading dataset from '{}'...", source);
    let body = download_text(source);

    if let Some(parent) = Path::new(&cache_path).parent() {
        fs::create_dir_all(parent).unwrap_or_else(|e| {
            panic!("Failed to create cache directory '{}': {}", parent.display(), e)
        });
    }

    let mut file = fs::File::create(&cache_path)
        .unwrap_or_else(|e| panic!("Failed to create cache file '{}': {}", cache_path, e));
    file.write_all(body.as_bytes())
        .unwrap_or_else(|e| panic!("Failed to write cache file '{}': {}", cache_path, e));

    println!("Cached dataset to '{}'", cache_path);
    cache_path
}

/// Deletes the cached local copy of a URL-sourced dataset, forcing the
/// next `load_wdbc_train_test` call for that URL to re-download it.
// pub fn clear_dataset_cache(url: &str) {
//     let cache_path = cache_path_for_url(url);
//     if Path::new(&cache_path).exists() {
//         fs::remove_file(&cache_path)
//             .unwrap_or_else(|e| panic!("Failed to remove cache file '{}': {}", cache_path, e));
//         println!("Removed cached dataset '{}'", cache_path);
//     }
// }

// ============================================================
// Parsing / preprocessing (unchanged from before)
// ============================================================

/// Load the WDBC CSV file, drop the `id` column, encode `diagnosis`
/// (M -> 1.0, B -> 0.0), and return raw (unnormalized) feature rows
/// alongside their labels.
fn load_raw(path: &str) -> (Vec<Vec<f64>>, Vec<f64>) {
    let content = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("Failed to read dataset at '{}': {}", path, e));

    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut labels: Vec<f64> = Vec::new();

    for (i, line) in content.lines().enumerate() {
        let line = line.trim().trim_matches('\u{feff}'); // strip stray BOM/whitespace
        if line.is_empty() {
            continue;
        }
        if i == 0 {
            continue; // header row
        }

        // Fields may be quoted (e.g. "M"); strip surrounding quotes per field.
        let fields: Vec<&str> = line.split(',').map(|f| f.trim_matches('"')).collect();
        if fields.len() < 32 {
            continue; // skip malformed/trailing lines
        }

        let diagnosis = fields[1];
        let label = match diagnosis {
            "M" => 1.0,
            "B" => 0.0,
            other => panic!("Unexpected diagnosis label: '{}'", other),
        };

        let features: Vec<f64> = fields[2..32]
            .iter()
            .map(|s| {
                s.parse::<f64>()
                    .unwrap_or_else(|_| panic!("Failed to parse feature value: '{}'", s))
            })
            .collect();

        rows.push(features);
        labels.push(label);
    }

    (rows, labels)
}

/// Z-score standardize each feature column using the given (mean, std)
/// per feature. Returns a new set of rows.
fn standardize(rows: &[Vec<f64>], means: &[f64], stds: &[f64]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| {
            row.iter()
                .zip(means.iter())
                .zip(stds.iter())
                .map(|((x, m), s)| if *s > 1e-12 { (x - m) / s } else { 0.0 })
                .collect()
        })
        .collect()
}

fn compute_mean_std(rows: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len() as f64;
    let n_features = rows[0].len();

    let mut means = vec![0.0; n_features];
    for row in rows {
        for (m, x) in means.iter_mut().zip(row.iter()) {
            *m += x;
        }
    }
    for m in means.iter_mut() {
        *m /= n;
    }

    let mut vars = vec![0.0; n_features];
    for row in rows {
        for ((v, x), m) in vars.iter_mut().zip(row.iter()).zip(means.iter()) {
            *v += (x - m).powi(2);
        }
    }
    let stds: Vec<f64> = vars.iter().map(|v| (v / n).sqrt()).collect();

    (means, stds)
}

fn rows_to_matrix(rows: &[Vec<f64>]) -> Matrix {
    let n_samples = rows.len();
    let n_features = rows[0].len();
    // Build as (n_features, n_samples) since that's the network's input layout.
    Matrix::from_fn(n_features, n_samples, |feat, sample| rows[sample][feat])
}

/// Loads the WDBC dataset, shuffles it, splits into train/test sets,
/// and standardizes features using statistics computed from the
/// training split only (avoids test-set leakage).
///
/// `source` may be either a local file path (e.g. "data/wdbc.csv") or an
/// HTTP(S) URL (e.g. "https://example.com/wdbc.csv"). URL sources are
/// downloaded once and cached under `data/` for subsequent runs.
pub fn load_wdbc_train_test(source: &str, test_fraction: f64, seed_shuffle: bool) -> TrainTestSplit {
    let local_path = resolve_source(source);
    let (mut rows, mut labels) = load_raw(&local_path);

    // Shuffle rows+labels together (Fisher-Yates via rand's slice shuffle on indices).
    let mut indices: Vec<usize> = (0..rows.len()).collect();
    if seed_shuffle {
        indices.shuffle(&mut thread_rng());
    }
    let rows_shuffled: Vec<Vec<f64>> = indices.iter().map(|&i| rows[i].clone()).collect();
    let labels_shuffled: Vec<f64> = indices.iter().map(|&i| labels[i]).collect();
    rows = rows_shuffled;
    labels = labels_shuffled;

    let n = rows.len();
    let n_test = ((n as f64) * test_fraction).round() as usize;
    let n_train = n - n_test;

    let train_rows = &rows[..n_train];
    let train_labels = &labels[..n_train];
    let test_rows = &rows[n_train..];
    let test_labels = &labels[n_train..];

    // Standardize using TRAIN statistics only.
    let (means, stds) = compute_mean_std(train_rows);
    let train_std = standardize(train_rows, &means, &stds);
    let test_std = standardize(test_rows, &means, &stds);

    let train = Dataset {
        inputs: rows_to_matrix(&train_std),
        targets: Matrix::new(1, train_labels.len(), train_labels.to_vec()),
    };
    let test = Dataset {
        inputs: rows_to_matrix(&test_std),
        targets: Matrix::new(1, test_labels.len(), test_labels.to_vec()),
    };

    TrainTestSplit { train, test }
}