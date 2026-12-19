plugins {
    id("com.android.application") version "8.7.2"
    id("org.jetbrains.kotlin.android") version "2.0.21"
}

android {
    namespace = "com.flint.engine"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.flint.engine.app"
        minSdk = 28
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        ndk {
            // Pure-Mojo AOT builds emit libflint_app.so for ARM64 devices and x86_64 emulators.
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            isJniDebuggable = true
        }
    }

    sourceSets {
        getByName("main") {
            // Place compiled Mojo shared libraries at src/main/jniLibs/<abi>/libflint_app.so
            jniLibs.srcDirs("src/main/jniLibs")
            assets.srcDirs("src/main/assets")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

dependencies {
    // Provides WindowInsetsCompat & ViewCompat used by FlintActivity for live IME inset height.
    implementation("androidx.core:core-ktx:1.15.0")
}
