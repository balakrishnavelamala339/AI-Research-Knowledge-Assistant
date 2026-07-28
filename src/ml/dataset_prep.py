import csv
import os
from typing import List, Tuple

from config.settings import settings

CATEGORIES = [
    "Artificial Intelligence",
    "Machine Learning",
    "Computer Vision",
    "Natural Language Processing",
    "Robotics",
    "Cyber Security",
    "Cloud Computing",
]


SEED_SNIPPETS = {
    "Artificial Intelligence": [
        "This paper explores general problem solving using knowledge representation and reasoning.",
        "We propose an intelligent agent architecture combining planning and perception.",
        "A survey of AI decision-making systems for autonomous environments.",
        "Reinforcement learning agents trained to optimize long-term reward in complex environments.",
        "This work discusses symbolic reasoning combined with neural approaches for hybrid AI systems.",
    ],
    "Machine Learning": [
        "We benchmark gradient boosting and random forest classifiers on tabular datasets.",
        "A study on regularization techniques to reduce overfitting in supervised learning models.",
        "This paper introduces a new feature selection method for high-dimensional data.",
        "Cross-validation strategies for evaluating model generalization performance.",
        "Ensemble learning methods combining multiple weak learners for improved accuracy.",
    ],
    "Computer Vision": [
        "A convolutional neural network architecture for real-time object detection.",
        "This paper presents an image segmentation method using encoder-decoder networks.",
        "We evaluate facial recognition accuracy under varying lighting conditions.",
        "A dataset and benchmark for optical character recognition in scanned documents.",
        "Video action recognition using spatiotemporal convolutional features.",
    ],
    "Natural Language Processing": [
        "This work introduces a transformer-based model for text summarization.",
        "We study named entity recognition performance across multiple languages.",
        "A sentiment analysis pipeline for social media text classification.",
        "This paper proposes a retrieval-augmented approach to open-domain question answering.",
        "Tokenization and subword segmentation strategies for low-resource languages.",
    ],
    "Robotics": [
        "This paper presents a path planning algorithm for autonomous mobile robots.",
        "We describe a robotic arm control system using inverse kinematics.",
        "A study on sensor fusion for simultaneous localization and mapping (SLAM).",
        "This work explores swarm robotics coordination for warehouse automation.",
        "Force feedback control for robotic grasping of irregular objects.",
    ],
    "Cyber Security": [
        "This paper analyzes intrusion detection systems using network traffic anomalies.",
        "A study on phishing detection using URL and content-based features.",
        "We propose a framework for vulnerability scanning in web applications.",
        "This work examines malware classification using static and dynamic analysis.",
        "Zero-trust architecture design for enterprise network security.",
    ],
    "Cloud Computing": [
        "This paper studies auto-scaling strategies for containerized microservices.",
        "A cost optimization model for multi-cloud resource allocation.",
        "We evaluate serverless function cold-start latency across providers.",
        "This work presents a load balancing algorithm for distributed cloud workloads.",
        "Data replication strategies for high-availability cloud storage systems.",
    ],
}


def generate_seed_dataset(output_path: str = None) -> str:

    output_path = output_path or os.path.join(settings.dataset_dir, "seed_dataset.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if os.path.exists(output_path):
        return output_path

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        for category, snippets in SEED_SNIPPETS.items():
            for snippet in snippets:
                writer.writerow([snippet, category])

    return output_path


def load_dataset(csv_path: str = None) -> Tuple[List[str], List[str]]:
    csv_path = csv_path or generate_seed_dataset()
    texts, labels = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels
