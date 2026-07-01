#[cfg(test)]
mod tests {
    use crate::{Activation, CostFunction, Network};
    use crate::matrix::Matrix;

    #[test]
    fn matrix_dot_basic() {
        let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Matrix::new(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let c = a.dot(&b);
        assert_eq!(c, Matrix::new(2, 2, vec![58.0, 64.0, 139.0, 154.0]));
    }

    #[test]
    fn matrix_transpose() {
        let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = a.transpose();
        assert_eq!(t, Matrix::new(3, 2, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
    }

    #[test]
    fn matrix_add_broadcast_bias() {
        let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bias = Matrix::new(2, 1, vec![10.0, 100.0]);
        let result = a.add(&bias);
        assert_eq!(
            result,
            Matrix::new(2, 3, vec![11.0, 12.0, 13.0, 104.0, 105.0, 106.0])
        );
    }

    #[test]
    fn relu_forward_and_derivative() {
        let z = Matrix::new(2, 2, vec![-1.0, 2.0, 0.0, 5.0]);
        let a = Activation::ReLU.forward(&z);
        assert_eq!(a, Matrix::new(2, 2, vec![0.0, 2.0, 0.0, 5.0]));
        let d = Activation::ReLU.derivative(&z, &a);
        assert_eq!(d, Matrix::new(2, 2, vec![0.0, 1.0, 0.0, 1.0]));
    }

    #[test]
    fn sigmoid_bounds() {
        let z = Matrix::new(1, 1, vec![0.0]);
        let a = Activation::Sigmoid.forward(&z);
        assert!((a.get(0, 0) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn mse_loss_zero_when_equal() {
        let out = Matrix::new(1, 3, vec![1.0, 2.0, 3.0]);
        let target = out.clone();
        let loss = CostFunction::MSE.calculate_loss(&out, &target);
        assert!(loss.abs() < 1e-12);
    }

    #[test]
    fn training_reduces_loss_on_xor() {
        let inputs = Matrix::new(2, 4, vec![0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        let targets = Matrix::new(1, 4, vec![0.0, 1.0, 1.0, 0.0]);

        let mut net = Network::new(&[2, 8, 1], CostFunction::BinaryCrossEntropy, 0.5, false);
        let initial_output = net.forward(&inputs);
        let initial_loss = net.loss(&initial_output, &targets);

        net.train(&inputs, &targets, 2000, 0);

        let final_output = net.forward(&inputs);
        let final_loss = net.loss(&final_output, &targets);
        assert!(final_loss < initial_loss);
    }
}