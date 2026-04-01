BUILDING_DATASET_CONFIGS = {
    "LEVIR-CD_1024": {
        "target_prompts": ["building", "house", "roof"],
        "background_prompts": ["ground", "road", "forest", "bare land"],
        "confidence_threshold": 0.2,
        "change_threshold": 0.6,
        "area_threshold": 200
    },

    "LEVIR-CD_256": {
        "target_prompts": ["building", "roof"],
        "background_prompts": ["ground"],
        "confidence_threshold": 0.3,
        "change_threshold": 0.6,
        "area_threshold": 200
    },

    "WHU-CD": {
        "target_prompts": ["building"],
        "background_prompts": ["ground", "car", "grass", "forest"],
        "confidence_threshold": 0.3,
        "change_threshold": 0.5,
        "area_threshold": 50
    },

    "BANDON": {
        "target_prompts": ["building"],
        "background_prompts": ["ground", "road", "forest", "bare land", "sea"],
        "confidence_threshold": 0.3,
        "change_threshold": 0.35,
        "area_threshold": 20
    },

    "S2Looking": {
        "target_prompts": ["building"],
        "background_prompts": ["ground", "road", "forest", "bare land"],
        "confidence_threshold": 0.3,
        "change_threshold": 0.45,
        "area_threshold": 20
    },
}