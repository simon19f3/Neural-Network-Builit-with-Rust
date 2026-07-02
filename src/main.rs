mod data;
mod matrix;
mod tests; 

use matrix::Matrix;
use rand::Rng;

// ============================================================
// 0. CONFIGURATION — CostFunction
// ============================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CostFunction {
    /// Mean Squared Error -> regression tasks
    MSE,
    /// Binary Cross-Entropy -> binary classification tasks
    BinaryCrossEntropy,
}

impl CostFunction {
    /// Average loss over a batch of predictions vs targets.
    /// `output` and `target` are both shape (n_outputs, batch_size).
    pub fn calculate_loss(&self, output: &Matrix, target: &Matrix) -> f64 {
        let batch_size = output.cols as f64;
        match self {
            CostFunction::MSE => {
                let diff = output.sub(target);
                diff.hadamard(&diff).sum() / (2.0 * batch_size)
            }
            CostFunction::BinaryCrossEntropy => {
                let eps = 1e-12; // avoid log(0)
                let mut loss = 0.0;
                for (o, t) in output.iter().zip(target.iter()) {
                    let o_clamped = o.clamp(eps, 1.0 - eps);
                    loss += -(t * o_clamped.ln() + (1.0 - t) * (1.0 - o_clamped).ln());
                }
                loss / batch_size
            }
        }
    }

    pub fn loss_derivative(&self, output: &Matrix, target: &Matrix) -> Matrix {
        match self {
            CostFunction::MSE => output.sub(target),
            CostFunction::BinaryCrossEntropy => {
                let eps = 1e-12;
                Matrix::from_fn(output.rows, output.cols, |r, c| {
                    let o = output.get(r, c).clamp(eps, 1.0 - eps);
                    let t = target.get(r, c);
                    (o - t) / (o * (1.0 - o))
                })
            }
        }
    }
}

// ============================================================
// 1. ACTIVATION FUNCTIONS
// ============================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    ReLU,
    Sigmoid,
    Linear,
}

impl Activation {
    pub fn forward(&self, z: &Matrix) -> Matrix {
        match self {
            Activation::ReLU => z.map(|x| x.max(0.0)),
            Activation::Sigmoid => z.map(|x| 1.0 / (1.0 + (-x).exp())),
            Activation::Linear => z.clone(),
        }
    }

    pub fn derivative(&self, z: &Matrix, a: &Matrix) -> Matrix {
        match self {
            Activation::ReLU => z.map(|x| if x > 0.0 { 1.0 } else { 0.0 }),
            Activation::Sigmoid => a.map(|x| x * (1.0 - x)),
            Activation::Linear => Matrix::ones(z.rows, z.cols),
        }
    }
}

// ============================================================
// 2. DATA STRUCTURES — Layer & Network
// ============================================================

pub struct Layer {
    pub weights: Matrix, // shape (out_dim, in_dim)
    pub biases: Matrix,  // shape (out_dim, 1)
    pub activation: Activation,

    // Cached values from the most recent forward pass (needed for backprop)
    pub last_input: Option<Matrix>, // A_{l-1}, shape (in_dim, batch)
    pub last_z: Option<Matrix>,     // Z_l,     shape (out_dim, batch)
    pub last_a: Option<Matrix>,     // A_l,     shape (out_dim, batch)
}

impl Layer {
    pub fn new(in_dim: usize, out_dim: usize, activation: Activation) -> Self {
        let mut rng = rand::thread_rng();

        let scale = match activation {
            Activation::ReLU => (2.0 / in_dim as f64).sqrt(),
            _ => (1.0 / in_dim as f64).sqrt(),
        };

        let weights = Matrix::from_fn(out_dim, in_dim, |_, _| {
            (rng.gen::<f64>() * 2.0 - 1.0) * scale
        });
        let biases = Matrix::zeros(out_dim, 1);

        Layer {
            weights,
            biases,
            activation,
            last_input: None,
            last_z: None,
            last_a: None,
        }
    }

    pub fn forward(&mut self, input: &Matrix) -> Matrix {
        let z = self.weights.dot(input).add(&self.biases);
        let a = self.activation.forward(&z);

        self.last_input = Some(input.clone());
        self.last_z = Some(z);
        self.last_a = Some(a.clone());

        a
    }
}

pub struct Network {
    pub layers: Vec<Layer>,
    pub cost_function: CostFunction,
    pub learning_rate: f64,
}

impl Network {
    pub fn new(
        layer_sizes: &[usize],
        cost_function: CostFunction,
        learning_rate: f64,
        linear_output: bool,
    ) -> Self {
        assert!(layer_sizes.len() >= 2, "Need at least input and output dims");

        let output_activation = match cost_function {
            CostFunction::BinaryCrossEntropy => Activation::Sigmoid,
            CostFunction::MSE => {
                if linear_output {
                    Activation::Linear
                } else {
                    Activation::Sigmoid
                }
            }
        };

        let mut layers = Vec::new();
        let n = layer_sizes.len();
        for i in 0..n - 1 {
            let activation = if i == n - 2 {
                output_activation
            } else {
                Activation::ReLU
            };
            layers.push(Layer::new(layer_sizes[i], layer_sizes[i + 1], activation));
        }

        Network {
            layers,
            cost_function,
            learning_rate,
        }
    }

    pub fn forward(&mut self, input: &Matrix) -> Matrix {
        let mut a = input.clone();
        for layer in self.layers.iter_mut() {
            a = layer.forward(&a);
        }
        a
    }

    pub fn loss(&self, output: &Matrix, target: &Matrix) -> f64 {
        self.cost_function.calculate_loss(output, target)
    }

    pub fn backward(&self, target: &Matrix) -> Vec<(Matrix, Matrix)> {
        let n_layers = self.layers.len();
        let mut grads: Vec<(Matrix, Matrix)> = Vec::with_capacity(n_layers);
        let mut delta: Matrix = Matrix::zeros(0, 0);

        for l in (0..n_layers).rev() {
            let layer = &self.layers[l];
            let z = layer.last_z.as_ref().unwrap();
            let a = layer.last_a.as_ref().unwrap();
            let a_prev = layer.last_input.as_ref().unwrap();

            if l == n_layers - 1 {
                let simplifies = (self.cost_function == CostFunction::BinaryCrossEntropy
                    && layer.activation == Activation::Sigmoid)
                    || (self.cost_function == CostFunction::MSE
                        && layer.activation == Activation::Linear);

                delta = if simplifies {
                    a.sub(target)
                } else {
                    let dloss_da = self.cost_function.loss_derivative(a, target);
                    let dact = layer.activation.derivative(z, a);
                    dloss_da.hadamard(&dact)
                };
            } else {
                let next_layer = &self.layers[l + 1];
                let dact = layer.activation.derivative(z, a);
                delta = next_layer.weights.transpose().dot(&delta).hadamard(&dact);
            }

            let batch_size = a_prev.cols as f64;
            let d_w = delta.dot(&a_prev.transpose()).scale(1.0 / batch_size);
            let d_b = delta.sum_axis1().scale(1.0 / batch_size);

            grads.push((d_w, d_b));
        }

        grads.reverse();
        grads
    }

    pub fn update(&mut self, grads: &[(Matrix, Matrix)]) {
        for (layer, (d_w, d_b)) in self.layers.iter_mut().zip(grads.iter()) {
            layer.weights = layer.weights.sub(&d_w.scale(self.learning_rate));
            layer.biases = layer.biases.sub(&d_b.scale(self.learning_rate));
        }
    }

    pub fn train(&mut self, inputs: &Matrix, targets: &Matrix, epochs: usize, print_every: usize) {
        for epoch in 0..epochs {
            let output = self.forward(inputs);
            let loss = self.loss(&output, targets);
            let grads = self.backward(targets);
            self.update(&grads);

            if print_every > 0 && (epoch % print_every == 0 || epoch == epochs - 1) {
                println!("Epoch {:>5} | Loss: {:.6}", epoch, loss);
            }
        }
    }

    pub fn predict(&mut self, inputs: &Matrix) -> Matrix {
        self.forward(inputs)
    }

    pub fn evaluate_binary(&mut self, inputs: &Matrix, targets: &Matrix) -> BinaryMetrics {
        let preds = self.predict(inputs);
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut tn = 0usize;
        let mut fn_ = 0usize;

        for i in 0..preds.cols {
            let predicted = if preds.get(0, i) >= 0.5 { 1.0 } else { 0.0 };
            let actual = targets.get(0, i);
            match (predicted as i32, actual as i32) {
                (1, 1) => tp += 1,
                (1, 0) => fp += 1,
                (0, 0) => tn += 1,
                (0, 1) => fn_ += 1,
                _ => unreachable!(),
            }
        }

        BinaryMetrics { tp, fp, tn, fn_ }
    }
}

pub struct BinaryMetrics {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub fn_: usize,
}

impl BinaryMetrics {
    pub fn accuracy(&self) -> f64 {
        let total = (self.tp + self.fp + self.tn + self.fn_) as f64;
        (self.tp + self.tn) as f64 / total
    }

    pub fn precision(&self) -> f64 {
        if self.tp + self.fp == 0 {
            0.0
        } else {
            self.tp as f64 / (self.tp + self.fp) as f64
        }
    }

    pub fn recall(&self) -> f64 {
        if self.tp + self.fn_ == 0 {
            0.0
        } else {
            self.tp as f64 / (self.tp + self.fn_) as f64
        }
    }

    pub fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }
}

// ============================================================
// DEMO / MAIN
// ============================================================

fn main() {
    println!("=== Breast Cancer Wisconsin (Diagnostic) — BinaryCrossEntropy classifier ===");
    breast_cancer_demo();

    println!("\n=== Demo: Binary Classification (XOR) using BinaryCrossEntropy ===");
    classification_demo();

    println!("\n=== Demo: Regression (y = 2x + 1, noisy) using MSE ===");
    regression_demo();
}

use std::fs;

fn breast_cancer_demo() {
    let url = "https://github.com/sharmaroshan/Breast-Cancer-Wisconsin/raw/refs/heads/master/wisconsin.csv";
    // let cache_path = "data/";  // Adjust if your cache name is different

    // === Automatic cleanup of previous cache ===
    if std::path::Path::new("data").exists() {
        println!("🧹 Cleaning previous data cache...");
        let _ = fs::remove_dir_all("data");  // Delete entire data folder safely
    }

    // Create fresh data directory
    fs::create_dir_all("data").expect("Failed to create data directory");

    // Now load (it will download and cache fresh)
    let split = data::load_wdbc_train_test(url, 0.2, true);

    println!(
        "Loaded {} train samples, {} test samples, {} features",
        split.train.inputs.cols, split.test.inputs.cols, split.train.inputs.rows
    );

    let mut net = Network::new(&[30, 16, 8, 1], CostFunction::BinaryCrossEntropy, 0.1, false);

    net.train(&split.train.inputs, &split.train.targets, 2000, 200);

    let train_metrics = net.evaluate_binary(&split.train.inputs, &split.train.targets);
    let test_metrics = net.evaluate_binary(&split.test.inputs, &split.test.targets);

    println!(
        "Train -> accuracy: {:.2}%  precision: {:.3}  recall: {:.3}  f1: {:.3}",
        train_metrics.accuracy() * 100.0,
        train_metrics.precision(),
        train_metrics.recall(),
        train_metrics.f1()
    );
    println!(
        "Test  -> accuracy: {:.2}%  precision: {:.3}  recall: {:.3}  f1: {:.3}",
        test_metrics.accuracy() * 100.0,
        test_metrics.precision(),
        test_metrics.recall(),
        test_metrics.f1()
    );
    println!(
        "Test confusion matrix -> TP: {}  FP: {}  TN: {}  FN: {}",
        test_metrics.tp, test_metrics.fp, test_metrics.tn, test_metrics.fn_
    );
}


fn classification_demo() {
    let inputs = Matrix::new(
        2,
        4,
        vec![
            0.0, 0.0, 1.0, 1.0,
            0.0, 1.0, 0.0, 1.0,
        ],
    );
    let targets = Matrix::new(1, 4, vec![0.0, 1.0, 1.0, 0.0]);

    let mut net = Network::new(&[2, 8, 1], CostFunction::BinaryCrossEntropy, 0.5, false);

    net.train(&inputs, &targets, 5000, 500);

    let preds = net.predict(&inputs);
    println!("Predictions vs Targets:");
    for i in 0..4 {
        println!(
            "  input=({:.0},{:.0}) -> pred={:.4} target={:.0}",
            inputs.get(0, i),
            inputs.get(1, i),
            preds.get(0, i),
            targets.get(0, i)
        );
    }
}

fn regression_demo() {
    let mut rng = rand::thread_rng();
    let n = 20;
    let mut x_vals = Vec::with_capacity(n);
    let mut y_vals = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 / 5.0;
        let noise: f64 = rng.gen_range(-0.05..0.05);
        x_vals.push(x);
        y_vals.push(2.0 * x + 1.0 + noise);
    }

    let inputs = Matrix::new(1, n, x_vals.clone());
    let targets = Matrix::new(1, n, y_vals.clone());

    let mut net = Network::new(&[1, 8, 1], CostFunction::MSE, 0.01, true);

    net.train(&inputs, &targets, 3000, 500);

    let preds = net.predict(&inputs);
    println!("Sample predictions vs targets:");
    for i in (0..n).step_by(4) {
        println!(
            "  x={:.2} -> pred={:.3} target={:.3}",
            x_vals[i],
            preds.get(0, i),
            y_vals[i]
        );
    }
}