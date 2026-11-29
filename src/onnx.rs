//! ONNX models as [`InferenceModel`]s (feature `onnx`), run by `tract-onnx`,
//! a pure-Rust ONNX runtime with no native libraries.

use std::path::Path;

use tract_onnx::prelude::*;

use crate::{check_output, ForesightError, InferenceModel, ModelSpec};

/// An ONNX network with one `[1, input_dim]` f32 input and one f32 output,
/// flattened to `output_dim` values.
pub struct OnnxModel {
    spec: ModelSpec,
    plan: Arc<TypedSimplePlan>,
}

impl std::fmt::Debug for OnnxModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxModel")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

fn err(e: impl std::fmt::Display) -> ForesightError {
    ForesightError::Parse(format!("onnx: {e}"))
}

impl OnnxModel {
    /// Loads an ONNX file. The output size is found by one zero-input run.
    ///
    /// # Errors
    ///
    /// Returns [`ForesightError::Parse`] when the file cannot be read,
    /// optimised or run, or produces no output.
    pub fn from_path(
        model_id: impl Into<String>,
        path: impl AsRef<Path>,
        input_dim: usize,
    ) -> Result<Self, ForesightError> {
        let bytes = std::fs::read(path.as_ref()).map_err(err)?;
        Self::from_bytes(model_id, &bytes, input_dim)
    }

    /// Loads an ONNX model from memory (see [`OnnxModel::from_path`]).
    ///
    /// # Errors
    ///
    /// As [`OnnxModel::from_path`].
    pub fn from_bytes(
        model_id: impl Into<String>,
        bytes: &[u8],
        input_dim: usize,
    ) -> Result<Self, ForesightError> {
        let plan = onnx()
            .model_for_read(&mut std::io::Cursor::new(bytes))
            .map_err(err)?
            .with_input_fact(0, f32::fact([1, input_dim]).into())
            .map_err(err)?
            .into_optimized()
            .map_err(err)?
            .into_runnable()
            .map_err(err)?;
        let mut model = Self {
            spec: ModelSpec {
                model_id: model_id.into(),
                input_dim,
                output_dim: 0,
            },
            plan,
        };
        model.spec.output_dim = model.run(&vec![0.0; input_dim])?.len();
        if model.spec.output_dim == 0 {
            return Err(err("model has an empty output"));
        }
        Ok(model)
    }

    fn run(&self, input: &[f32]) -> Result<Vec<f32>, ForesightError> {
        let tensor: Tensor =
            tract_ndarray::Array2::from_shape_vec((1, input.len()), input.to_vec())
                .map_err(err)?
                .into();
        let outputs = self.plan.run(tvec!(tensor.into())).map_err(err)?;
        let view = outputs[0].to_plain_array_view::<f32>().map_err(err)?;
        Ok(view.iter().copied().collect())
    }
}

impl InferenceModel for OnnxModel {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn infer(&self, input: &[f32]) -> Result<Vec<f32>, ForesightError> {
        if input.len() != self.spec.input_dim {
            return Err(ForesightError::DimensionMismatch {
                model_id: self.spec.model_id.clone(),
                expected: self.spec.input_dim,
                actual: input.len(),
            });
        }
        if input.iter().any(|v| !v.is_finite()) {
            return Err(ForesightError::InvalidInput(format!(
                "model `{}` input",
                self.spec.model_id
            )));
        }
        let out = self.run(input)?;
        check_output(&self.spec, &out)?;
        Ok(out)
    }
}
