plugins {
    kotlin("jvm") version "2.0.0"     // use latest available
    application
}

repositories { mavenCentral() }

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime:1.22.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.0")
    testImplementation(kotlin("test")) // brings kotlin-test + JUnit 5
}

kotlin {
    jvmToolchain(17)
}

application {
    mainClass.set("MainKt") // matches the file with main()
}

tasks.test {
    useJUnitPlatform()
}
