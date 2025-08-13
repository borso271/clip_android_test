package clip_demo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.nio.IntBuffer // Changed from LongBuffer
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.sqrt

class CLIPDemo(
    private val imageEncoderPath: String,
    private val textEncoderPath: String
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private lateinit var imageSession: OrtSession
    private lateinit var textSession: OrtSession
    private lateinit var bpeTokenizer: BPETokenizer // Added BPETokenizer

    init {
        try {
            imageSession = env.createSession(imageEncoderPath, OrtSession.SessionOptions())
            textSession = env.createSession(textEncoderPath, OrtSession.SessionOptions())
            bpeTokenizer = BPETokenizer() // Initialize BPETokenizer
        } catch (e: Exception) {
            e.printStackTrace()
            // Handle initialization error
        }
    }

    fun generateTextEmbedding(text: String): FloatArray {
        val token = bpeTokenizer.tokenize(text) // Use BPETokenizer
        val inputIds = token.first // IntArray
        val shape = token.second // LongArray

        val inputIdsBuffer = IntBuffer.wrap(inputIds) // Use IntBuffer

        val inputs = mapOf(
            "input.1" to OnnxTensor.createTensor(env, inputIdsBuffer, shape) // Input name is "input.1"
        )

        val results = textSession.run(inputs)
        @Suppress("UNCHECKED_CAST")
        val embedding = (results.get(0).value as Array<FloatArray>)[0]
        return embedding
    }

    fun generateImageEmbedding(imageFile: File): FloatArray {
        val image = ImageIO.read(imageFile)
        val preprocessedImage = preprocessImage(image)

        val inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(preprocessedImage), longArrayOf(1, 3, 224, 224))

        val results = imageSession.run(mapOf("input.1" to inputTensor))
        @Suppress("UNCHECKED_CAST")
        val embedding = (results.get(0).value as Array<FloatArray>)[0]
        return embedding
    }

    private fun preprocessImage(image: BufferedImage): FloatArray {
        // This is a simplified preprocessing. CLIP models typically expect:
        // 1. Resize to 224x224
        // 2. Center crop (if aspect ratio is not 1:1)
        // 3. Convert to RGB
        // 4. Normalize with mean (0.48145466, 0.4578275, 0.40821073) and std (0.26862954, 0.26130258, 0.27577711)
        // 5. Transpose from HWC to CHW

        val resizedImage = BufferedImage(224, 224, BufferedImage.TYPE_INT_RGB)
        val g = resizedImage.createGraphics()
        g.drawImage(image, 0, 0, 224, 224, null)
        g.dispose()

        val floatArray = FloatArray(3 * 224 * 224)
        val mean = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        val std = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)

        for (y in 0 until 224) {
            for (x in 0 until 224) {
                val pixel = resizedImage.getRGB(x, y)
                val r = ((pixel shr 16) and 0xFF) / 255.0f
                val g = ((pixel shr 8) and 0xFF) / 255.0f
                val b = (pixel and 0xFF) / 255.0f

                // Normalize and transpose to CHW
                floatArray[0 * 224 * 224 + y * 224 + x] = (r - mean[0]) / std[0]
                floatArray[1 * 224 * 224 + y * 224 + x] = (g - mean[1]) / std[1]
                floatArray[2 * 224 * 224 + y * 224 + x] = (b - mean[2]) / std[2]
            }
        }
        return floatArray
    }

    fun cosineSimilarity(embedding1: FloatArray, embedding2: FloatArray): Float {
        require(embedding1.size == embedding2.size) { "Embeddings must have the same size" }

        var dotProduct = 0.0f
        var norm1 = 0.0f
        var norm2 = 0.0f

        for (i in embedding1.indices) {
            dotProduct += embedding1[i] * embedding2[i]
            norm1 += embedding1[i] * embedding1[i]
            norm2 += embedding2[i] * embedding2[i]
        }

        return dotProduct / (sqrt(norm1) * sqrt(norm2))
    }

    fun close() {
        imageSession.close()
        textSession.close()
        env.close()
    }

    fun inspectModelInputs(modelPath: String) {
        val session = env.createSession(modelPath, OrtSession.SessionOptions())
        println("\n--- Model Input Inspection: $modelPath ---")
        session.inputInfo.forEach { (name, info) ->
            println("Input Name: $name")
            println("  NodeInfo toString: $info")
            println("  ValueInfo toString: ${info.getInfo()}")
        }
        session.close()
        println("----------------------------------------")
    }
}
