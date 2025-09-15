#!/usr/bin/env python3
"""
TensorFlow Lite to C Header File Converter
Converts .tflite model files to C header format for embedded and edge AI deployment

Usage:
    python tflite_to_h.py model.tflite [output_file.h]
"""

import os
import sys
import argparse
from pathlib import Path


def convert_tflite_to_header(tflite_path, output_path=None, array_name=None):
    """
    Convert TensorFlow Lite model file to C header file

    Args:
        tflite_path (str): Path to input .tflite file
        output_path (str): Path to output .h file, auto-generated if None
        array_name (str): C array variable name, auto-generated if None
    """

    # Check if input file exists
    if not os.path.exists(tflite_path):
        raise FileNotFoundError(f"Input file not found: {tflite_path}")

    # Get file information
    input_path = Path(tflite_path)
    file_size = input_path.stat().st_size

    # Generate output filename
    if output_path is None:
        output_path = input_path.with_suffix('.h')

    # Generate array name
    if array_name is None:
        # Convert filename to valid C identifier
        array_name = input_path.stem.replace('-', '_').replace('.', '_')
        # Ensure it starts with a letter
        if not array_name[0].isalpha():
            array_name = 'model_' + array_name

    # Generate header guard macro
    header_guard = f"{array_name.upper()}_H"

    # Read binary file
    with open(tflite_path, 'rb') as f:
        model_data = f.read()

    # Write header file
    with open(output_path, 'w') as f:
        # Write file header comment
        f.write(f"/*\n")
        f.write(f" * TensorFlow Lite model converted from: {input_path.name}\n")
        f.write(f" * Model size: {file_size} bytes\n")
        f.write(f" * Generated automatically - DO NOT EDIT\n")
        f.write(f" */\n\n")

        # Write header guard
        f.write(f"#ifndef {header_guard}\n")
        f.write(f"#define {header_guard}\n\n")

        # Write necessary includes
        f.write("#ifdef __cplusplus\n")
        f.write("extern \"C\" {\n")
        f.write("#endif\n\n")

        # Write array size constant
        f.write(f"// Model size in bytes\n")
        f.write(f"#define {array_name.upper()}_SIZE {file_size}\n\n")

        # Write array declaration
        f.write(f"// TensorFlow Lite model data\n")
        f.write(f"extern const unsigned char {array_name}_data[{file_size}];\n")
        f.write(f"extern const int {array_name}_size;\n\n")

        # Write array definition
        f.write(f"// Model data definition\n")
        f.write(f"const unsigned char {array_name}_data[{file_size}] = {{\n")

        # Write data in hexadecimal format, 16 bytes per line
        for i in range(0, len(model_data), 16):
            chunk = model_data[i:i + 16]
            hex_values = [f"0x{byte:02x}" for byte in chunk]
            f.write(f"    {', '.join(hex_values)}")

            # Add comma if not the last line
            if i + 16 < len(model_data):
                f.write(",")
            f.write("\n")

        f.write(f"}};\n\n")

        # Write size variable definition
        f.write(f"const int {array_name}_size = {file_size};\n\n")

        # End conditional compilation
        f.write("#ifdef __cplusplus\n")
        f.write("}\n")
        f.write("#endif\n\n")
        f.write(f"#endif // {header_guard}\n")

    return output_path, file_size, array_name


def main():
    parser = argparse.ArgumentParser(
        description="Convert TensorFlow Lite model to C header file format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python tflite2h.py model.tflite
    python tflite2h.py model.tflite my_model.h
    python tflite2h.py model.tflite --array-name my_custom_model
    python tflite2h.py "path with spaces/model.tflite"
    
    python tflite2h.py "D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\val=77.39\0708\custom_model_int8.tflite"
        """
    )

    parser.add_argument(
        'input_file',
        help='Path to input .tflite file (use quotes if path contains spaces or special characters)'
    )

    parser.add_argument(
        'output_file',
        nargs='?',
        default=None,
        help='Path to output .h file (optional, defaults to input filename with .h extension)'
    )

    parser.add_argument(
        '--array-name',
        help='C array variable name (optional, auto-generated from filename)'
    )

    args = parser.parse_args()

    try:
        output_path, file_size, array_name = convert_tflite_to_header(
            args.input_file,
            args.output_file,
            args.array_name
        )

        print(f"Conversion successful!")
        print(f"Input file: {args.input_file}")
        print(f"Output file: {output_path}")
        print(f"Model size: {file_size} bytes ({file_size / 1024:.1f} KB)")
        print(f"Array name: {array_name}_data")
        print(f"\nUsage in C/C++:")
        print(f"   #include \"{Path(output_path).name}\"")
        print(f"   // Model data: {array_name}_data")
        print(f"   // Model size: {array_name}_size or {array_name.upper()}_SIZE")

    except Exception as e:
        print(f"Conversion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()