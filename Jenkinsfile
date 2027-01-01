pipeline {
    agent any
    stages {
        stage('Installer') {
            steps {
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install -r requirements.txt -r requirements-dev.txt
                '''
            }
        }
        stage('Entrainer') {
            steps { sh '. venv/bin/activate && python -m ci.entrainer_ci' }
        }
        stage('Tester') {
            steps { sh '. venv/bin/activate && python -m pytest tests -v' }
        }
        stage('Image') {
            steps { sh 'docker build -f docker/Dockerfile -t panne-api:jenkins .' }
        }
    }
}