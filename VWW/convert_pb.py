# simple_onnx_to_pb_converter.py
# Simple ONNX to TensorFlow .pb model converter with JSON correction

import os
import onnx
import subprocess
import tensorflow as tf


def get_onnx_input_info(onnx_path):
    """Get ONNX model input information"""
    try:
        onnx_model = onnx.load(onnx_path)
        input_info = onnx_model.graph.input[0]

        # Get input shape
        input_shape = []
        for dim in input_info.type.tensor_type.shape.dim:
            if dim.dim_value:
                input_shape.append(dim.dim_value)
            else:
                input_shape.append(-1)  # Use -1 for dynamic dimensions

        input_name = input_info.name

        print(f"ONNX input information:")
        print(f"  Name: {input_name}")
        print(f"  Shape: {input_shape}")

        return input_name, input_shape

    except Exception as e:
        print(f"Failed to get ONNX input information: {e}")
        return "input", [1, 3, 224, 224]  # Default shape


def create_flatten_replacement_json(output_dir, op_name="Flatten_10", input_name="input.16"):
    """Create Parameter Replacement JSON file for Flatten operation"""

    replacement_config = {
        "format_version": 1,
        "operations": [
            {
                "op_name": op_name,
                "param_target": "inputs",
                "param_name": input_name,
                "pre_process_transpose_perm": [0, 3, 1, 2]  # NCHW -> NHWC variant
            },
            {
                "op_name": op_name,
                "param_target": "attributes",
                "param_name": "axis",
                "values": 1
            }
        ]
    }

    json_path = os.path.join(output_dir, "replace.json")

    try:
        import json
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(replacement_config, f, indent=2, ensure_ascii=False)

        print(f"✓ Created Parameter Replacement JSON: {json_path}")
        return json_path
    except Exception as e:
        print(f"✗ Failed to create JSON file: {e}")
        return None


def convert_onnx_to_pb(onnx_path, output_dir=None, use_replacement_json=False):
    """Convert ONNX to TensorFlow .pb model using onnx2tf"""

    if output_dir is None:
        output_dir = r"D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0711_lre-2_decay_7635"

    # Get ONNX input information
    input_name, input_shape = get_onnx_input_info(onnx_path)

    print(f"\nStarting conversion...")
    print(f"Input ONNX: {onnx_path}")
    print(f"Output directory: {output_dir}")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    try:
        # Build onnx2tf command
        cmd = [
            "onnx2tf",
            "-i", onnx_path,
            "-o", output_dir,
            "-osd",  # Output signed SavedModel
            # "--non_verbose"
            "-v", "info"
        ]

        # If there are dynamic dimensions, fix batch size to 1
        if -1 in input_shape:
            cmd.extend(["-b", "1"])
            print("Detected dynamic dimensions, fixing batch size to 1")

        # If Parameter Replacement JSON is enabled
        if use_replacement_json:
            json_path = create_flatten_replacement_json(output_dir)
            if json_path:
                cmd.extend(["-prf", json_path])
                print("✓ Enabled Parameter Replacement JSON correction")

        print(f"Executing command: {' '.join(cmd)}")

        # Execute conversion
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)

        print("✓ onnx2tf conversion completed")

        # Find generated saved_model.pb file
        pb_file = os.path.join(output_dir, "saved_model.pb")

        if os.path.exists(pb_file):
            print(f"✓ Found generated .pb file: {pb_file}")

            # Verify model
            verify_pb_model(output_dir)

            return True, pb_file
        else:
            print("✗ saved_model.pb file not found")
            return False, None

    except subprocess.CalledProcessError as e:
        print(f"✗ onnx2tf conversion failed:")
        print(f"Standard output: {e.stdout}")
        print(f"Error output: {e.stderr}")
        return False, None
    except Exception as e:
        print(f"✗ Conversion failed: {e}")
        return False, None


def verify_pb_model(model_path):
    """Verify the generated .pb model"""
    try:
        print(f"\nVerifying .pb model...")

        # Load SavedModel
        model = tf.saved_model.load(model_path)

        # Check signatures
        if hasattr(model, 'signatures') and len(model.signatures) > 0:
            print(f"✓ Model contains {len(model.signatures)} signature(s):")
            for name, sig in model.signatures.items():
                print(f"  - {name}")

                # Get input/output information
                inputs = sig.structured_input_signature[1]
                outputs = sig.structured_outputs

                for input_name, input_spec in inputs.items():
                    print(f"    Input {input_name}: shape={input_spec.shape}, dtype={input_spec.dtype}")

                for output_name, output_spec in outputs.items():
                    print(f"    Output {output_name}: shape={output_spec.shape}, dtype={output_spec.dtype}")
        else:
            print("✗ Model has no signatures")
            return False

        # Simple inference test
        print(f"\nTesting model inference...")
        serving_func = model.signatures['serving_default']

        # Get specifications of the first input
        input_specs = list(serving_func.structured_input_signature[1].values())
        input_spec = input_specs[0]

        # Create test input
        test_input = tf.random.normal(input_spec.shape, dtype=input_spec.dtype)

        # Execute inference
        output = serving_func(test_input)

        output_values = list(output.values())
        print(f"✓ Inference test successful")
        print(f"  Input shape: {test_input.shape}")
        print(f"  Output shape: {output_values[0].shape}")

        return True

    except Exception as e:
        print(f"✗ Model verification failed: {e}")
        return False


def list_model_files(model_dir):
    """List files in the model directory"""
    print(f"\nModel directory contents:")
    for root, dirs, files in os.walk(model_dir):
        level = root.replace(model_dir, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            file_path = os.path.join(root, file)
            file_size = os.path.getsize(file_path)
            if file_size > 1024 * 1024:  # > 1MB
                size_str = f"{file_size / (1024 * 1024):.1f}MB"
            elif file_size > 1024:  # > 1KB
                size_str = f"{file_size / 1024:.1f}KB"
            else:
                size_str = f"{file_size}B"
            print(f'{subindent}{file} ({size_str})')


def main():
    """Main function"""
    print("=" * 60)
    print("Simple ONNX → TensorFlow .pb Converter")
    print("=" * 60)

    # Set ONNX model path
    onnx_path = r"D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0711_lre-2_decay_7635\0711.onnx"

    # Check input file
    if not os.path.exists(onnx_path):
        print(f"✗ ONNX file does not exist: {onnx_path}")
        print("Please modify the onnx_path variable in the script to the correct file path")
        return

    # Execute conversion
    success, pb_path = convert_onnx_to_pb(onnx_path, use_replacement_json=False)

    if success:
        output_dir = os.path.dirname(pb_path)

        # List generated files
        list_model_files(output_dir)

        print(f"\n{'=' * 60}")
        print("✓ Conversion successful!")
        print(f"Input ONNX: {onnx_path}")
        print(f"Output .pb: {pb_path}")
        print(f"Model directory: {output_dir}")
        print("=" * 60)

        # Usage instructions
        print(f"\nUsing the generated model:")
        print(f"1. Load model: model = tf.saved_model.load('{output_dir}')")
        print(f"2. Get inference function: infer = model.signatures['serving_default']")
        print(f"3. Execute inference: output = infer(input_tensor)")
    else:
        print(f"\n✗ Conversion failed")
        print("Please check:")
        print("1. Is onnx2tf properly installed: pip install onnx2tf")
        print("2. Is the ONNX file valid")
        print("3. Is there sufficient disk space")


if __name__ == "__main__":
    main()