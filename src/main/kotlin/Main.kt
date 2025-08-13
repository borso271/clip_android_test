import clip_demo.CLIPDemo
import java.io.File

fun main() {
    val imageEncoderPath = "src/clip_quant_models/clip-image-encoder-quant-int8.ort"
    val textEncoderPath = "src/clip_quant_models/clip-text-encoder-quant-int8.ort"
    val labelsFilePath = "src/labels.txt"
    val imagesDirPath = "src/images"

    val clipDemo = CLIPDemo(imageEncoderPath, textEncoderPath)

    try {
        // 1. Read labels and generate text embeddings
        val labels = File(labelsFilePath).readLines().filter { it.isNotBlank() }
        println("Generating text embeddings for ${labels.size} labels...")
                val labelEmbeddings = labels.associateWith { label -> clipDemo.generateTextEmbedding(label) }
        println("Text embeddings generated.")

        // 2. Process images
        val imagesDir = File(imagesDirPath)
        if (!imagesDir.exists() || !imagesDir.isDirectory) {
            println("Error: Images directory not found at $imagesDirPath")
            return
        }

        val imageFiles = imagesDir.listFiles { file -> file.isFile && file.extension.lowercase() in listOf("jpg", "jpeg", "png") }
        if (imageFiles.isNullOrEmpty()) {
            println("No image files found in $imagesDirPath")
            return
        }

        println("Classifying ${imageFiles.size} images...")
        imageFiles.forEach {
            println("\nClassifying image: ${it.name}")
            val imageEmbedding = clipDemo.generateImageEmbedding(it)

            var bestMatchLabel: String? = null
            var highestSimilarity = -1.0f

            labelEmbeddings.forEach {
                val similarity = clipDemo.cosineSimilarity(imageEmbedding, it.value)
                if (similarity > highestSimilarity) {
                    highestSimilarity = similarity
                    bestMatchLabel = it.key
                }
            }
            println("Predicted label for ${it.name}: $bestMatchLabel (Similarity: %.4f)".format(highestSimilarity))
        }

    } catch (e: Exception) {
        e.printStackTrace()
        println("An error occurred during classification.")
    } finally {
        clipDemo.close()
    }
}
