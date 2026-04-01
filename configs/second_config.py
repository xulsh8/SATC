SECOND_DATASET_CONFIGS = {
    "building": {
        "target_prompts": ["building"],
        "background_prompts": ["ground", "road", "forest", "bare land", "cropland"],
        "confidence_threshold": 0.3,
        "change_threshold": 0.3,
        "area_threshold": 20,
        "label_color": (0, 0, 128), # BGR format
    },

    "tree": {
        "target_prompts": ["tree, forest"],
        "background_prompts": [],
        "confidence_threshold": 0.3,
        "change_threshold": 0.35,
        "area_threshold": 100,
        "label_color": (0, 255, 0), # BGR format
    },

    "water": {
        "target_prompts": ["water, lake, pond"],
        "background_prompts": [],
        "confidence_threshold": 0.3,
        "change_threshold": 0.4,
        "area_threshold": 1,
        "label_color": (255, 0, 0), # BGR format
    },

    "low_vegetation": {
        "target_prompts": ["low vegetation", "grass", "grassland"],
        "background_prompts": [],
        "confidence_threshold": 0.2,
        "change_threshold": 0.4,
        "area_threshold": 1,
        "label_color": (0, 128, 0), # BGR format
    },

    "surface": {
        "target_prompts": ["ground", "bare land"],
        "background_prompts": [],
        "confidence_threshold": 0.3,
        "change_threshold": 0.2,
        "area_threshold": 1,
        "label_color": (128, 128, 128), # BGR format
    },

    "playground": {
        "target_prompts": ["building"],
        "background_prompts": ["ground", "road", "forest", "bare land", "cropland"],
        "confidence_threshold": 0.2,
        "change_threshold": 0.2,
        "area_threshold": 1,
        "label_color": (0, 0, 255)
    },
}