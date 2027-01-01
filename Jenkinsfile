// RAGForge CI pipeline.
//
// Every stage delegates to scripts/ci.py, which is plain Python and behaves
// the same on Windows and Linux agents. The same stages can be run locally:
//     python scripts/ci.py all
//
// Requirements on the agent: Git and a Python 3.11 or 3.12 interpreter
// (parameter PYTHON). No Docker, GPU, API key or network access is needed
// after dependencies are installed, except for the optional audit stage.

def venvPython() {
    return isUnix() ? '.ci-venv/bin/python' : '.ci-venv\\Scripts\\python.exe'
}

def run(String command) {
    if (isUnix()) {
        sh command
    } else {
        bat command
    }
}

def ci(String stages) {
    run("${venvPython()} scripts/ci.py ${stages}")
}

pipeline {
    agent any

    options {
        timestamps()
        timeout(time: 45, unit: 'MINUTES')
        // Model loading and benchmarks are memory hungry: never run two builds
        // of this project on the same machine at once.
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '20', artifactNumToKeepStr: '5'))
    }

    parameters {
        string(name: 'PYTHON', defaultValue: 'python',
               description: 'Python 3.11 or 3.12 interpreter available on the agent')
        booleanParam(name: 'RUN_AUDIT', defaultValue: false,
                     description: 'Query the vulnerability database (needs network)')
        booleanParam(name: 'RUN_REAL_MODEL_TESTS', defaultValue: false,
                     description: 'Run tests that load real embedding checkpoints (downloads models)')
        booleanParam(name: 'RELEASE', defaultValue: false,
                     description: 'Run the release stage (tagged commit and manual approval required)')
    }

    environment {
        PIP_DISABLE_PIP_VERSION_CHECK = '1'
        PYTHONUTF8 = '1'
        // Keep every cache inside the workspace so cleanup removes it.
        RAGFORGE_DATA_DIR = "${WORKSPACE}/.ragforge/data"
    }

    stages {
        stage('Environment') {
            steps {
                run("${params.PYTHON} --version")
                run("${params.PYTHON} -m venv .ci-venv")
                run("${venvPython()} -m pip install --quiet -c constraints/dev.txt -e \".[dev,serve,pdf,qdrant,telemetry,eval]\"")
                run("${venvPython()} -m ragforge doctor")
            }
        }

        stage('Lint and types') {
            steps { ci('lint types') }
        }

        stage('Tests') {
            steps { ci('test') }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'build/reports/junit.xml'
                    archiveArtifacts allowEmptyArchive: true, artifacts: 'build/reports/coverage.xml'
                }
            }
        }

        stage('Real-model tests') {
            when { expression { return params.RUN_REAL_MODEL_TESTS } }
            steps {
                run("${venvPython()} -m pip install --quiet -e \".[embeddings]\"")
                run("${venvPython()} -m pytest -m real_model -q")
            }
        }

        stage('Repository hygiene') {
            steps { ci('secrets') }
        }

        stage('Dependency audit') {
            when { expression { return params.RUN_AUDIT } }
            steps {
                // Findings are informational: report them, do not fail the build.
                catchError(buildResult: 'UNSTABLE', stageResult: 'UNSTABLE') { ci('audit') }
            }
        }

        stage('Build and package smoke test') {
            steps { ci('build package') }
            post {
                success { archiveArtifacts artifacts: 'dist/*', fingerprint: true }
            }
        }

        stage('Benchmark smoke test') {
            steps { ci('bench') }
        }

        stage('Release') {
            // Disabled unless explicitly requested on a tagged commit. Publishing
            // needs the owner's approval and a PyPI token stored as the Jenkins
            // credential 'pypi-token'; the token is never echoed.
            when {
                allOf {
                    expression { return params.RELEASE }
                    buildingTag()
                }
            }
            steps {
                run("${venvPython()} scripts/check_release.py")
                input message: 'Upload dist/* to PyPI as ragforge-amir?', ok: 'Publish'
                withCredentials([string(credentialsId: 'pypi-token', variable: 'TWINE_PASSWORD')]) {
                    withEnv(['TWINE_USERNAME=__token__', 'TWINE_NON_INTERACTIVE=1']) {
                        run("${venvPython()} -m twine upload dist/*")
                    }
                }
            }
        }
    }

    post {
        cleanup {
            // Remove only what this build created inside its own workspace.
            dir('.ci-venv') { deleteDir() }
            dir('.ragforge') { deleteDir() }
            dir('build') { deleteDir() }
        }
    }
}
