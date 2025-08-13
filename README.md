# Kotlin CLIP Image Classifier

This project is a command-line application written in Kotlin that demonstrates image classification using pre-trained CLIP (Contrastive Language-Image Pre-training) models. It leverages ONNX Runtime for model inference and a custom BPE tokenizer for text processing.

**This project is an adaptation of the core logic from [greyovo's CLIP-android-demo](https://github.com/greyovo/CLIP-android-demo) project, tailored for a JVM-based testing and demonstration environment.**

The application classifies images found in the `src/images` directory against a list of labels provided in `src/labels.txt`, printing the predicted label and its similarity score to the console.

## Features

*   **Image Classification**: Classifies images using a CLIP image encoder.
*   **Text Encoding**: Generates text embeddings for labels using a CLIP text encoder and a custom BPE tokenizer.
*   **Cosine Similarity**: Calculates the similarity between image and text embeddings to determine the best matching label.
*   **ONNX Runtime**: Utilizes ONNX Runtime for efficient model inference.

## Project Structure

*   `src/main/kotlin/Main.kt`: The main entry point of the application, orchestrating the image classification process.
*   `src/main/kotlin/clip_demo/CLIPDemo.kt`: Contains the core logic for loading CLIP models, generating image and text embeddings, and calculating cosine similarity.
*   `src/main/kotlin/clip_demo/BPETokenizer.kt`: Implements the Byte-Pair Encoding (BPE) tokenizer necessary for processing text inputs for the CLIP text encoder.
*   `src/clip_quant_models/`: Directory containing the quantized ONNX CLIP image and text encoder models (`clip-image-encoder-quant-int8.ort`, `clip-text-encoder-quant-int8.ort`).
*   `src/images/`: Directory where input images for classification should be placed.
*   `src/labels.txt`: A text file containing the list of labels (one per line) to be used for classification.
*   `src/main/resources/bpe_vocab`: The vocabulary file required by the `BPETokenizer`.
*   `download_android_models.py`: Python script to download the necessary ONNX models.

## How to Run

1.  **Prerequisites**:
    *   Java Development Kit (JDK) 17 or higher.
    *   Gradle (usually bundled with the project, so just `./gradlew` should work).
    *   Python 3 and `pip` for model download.

2.  **Download Models**:
    The ONNX models are not included in the repository. You need to download them using the provided Python script:
    ```bash
    pip install huggingface_hub
    python download_android_models.py
    ```
    This will place the `clip-image-encoder-quant-int8.ort` and `clip-text-encoder-quant-int8.ort` files into the `src/clip_quant_models/` directory.

3.  **Vocabulary File**:
    The `bpe_vocab` file, required by the tokenizer, is included in the `src/main/resources/` directory of this repository.

4.  **Input Data**:
    *   Place your `.jpeg` or `.png` images into the `src/images/` directory.
    *   Edit `src/labels.txt` to include the labels you want to use for classification, one label per line.

5.  **Execute**:
    Navigate to the project's root directory in your terminal and run the application using Gradle:
    ```bash
    ./gradlew run
    ```
    The classification results will be printed to the console.

## Acknowledgements

This project adapts core logic from **greyovo's CLIP-android-demo** ([https://github.com/greyovo/CLIP-android-demo](https://github.com/greyovo/CLIP-android-demo)). Their work provided a crucial foundation for implementing the CLIP model inference and BPE tokenization in a Kotlin environment.