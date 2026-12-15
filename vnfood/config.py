import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("VNFOOD_DATA", ROOT / "data" / "30VNFoods"))
CHECKPOINT_DIR = Path(os.environ.get("VNFOOD_CHECKPOINTS", ROOT / "checkpoints"))
RESULTS_DIR = ROOT / "results"

SPLITS = {"train": "Train", "val": "Validate", "test": "Test"}

# Folder names as they appear in the Kaggle archive, in label order.
CLASSES = [
    "Banh beo", "Banh bot loc", "Banh can", "Banh canh", "Banh chung",
    "Banh cuon", "Banh duc", "Banh gio", "Banh khot", "Banh mi",
    "Banh pia", "Banh tet", "Banh trang nuong", "Banh xeo", "Bun bo Hue",
    "Bun dau mam tom", "Bun mam", "Bun rieu", "Bun thit nuong", "Ca kho to",
    "Canh chua", "Cao lau", "Chao long", "Com tam", "Goi cuon",
    "Hu tieu", "Mi quang", "Nem chua", "Pho", "Xoi xeo",
]

DISHES = {
    "Banh beo": ("Bánh bèo", "Steamed rice cakes in small dishes, topped with dried shrimp and scallion oil."),
    "Banh bot loc": ("Bánh bột lọc", "Chewy, translucent tapioca dumplings filled with shrimp and pork."),
    "Banh can": ("Bánh căn", "Small rice-flour cakes cooked in clay molds, eaten with fish sauce and pickles."),
    "Banh canh": ("Bánh canh", "Thick tapioca or rice noodles in a rich broth, often with crab or pork."),
    "Banh chung": ("Bánh chưng", "Square sticky rice cake with mung bean and pork, wrapped in dong leaves for Tet."),
    "Banh cuon": ("Bánh cuốn", "Thin steamed rice sheets rolled around minced pork and wood ear mushroom."),
    "Banh duc": ("Bánh đúc", "Soft rice or corn flour cake, served plain or with a minced pork topping."),
    "Banh gio": ("Bánh giò", "Pyramid-shaped rice flour dumpling with pork and mushroom, wrapped in banana leaf."),
    "Banh khot": ("Bánh khọt", "Bite-sized crispy coconut rice pancakes topped with shrimp."),
    "Banh mi": ("Bánh mì", "Vietnamese baguette sandwich with pâté, cold cuts, pickles and herbs."),
    "Banh pia": ("Bánh pía", "Flaky pastry from Soc Trang filled with mung bean, durian and salted egg yolk."),
    "Banh tet": ("Bánh tét", "Cylindrical sticky rice cake with mung bean and pork, a southern Tet staple."),
    "Banh trang nuong": ("Bánh tráng nướng", "Rice paper grilled over charcoal with egg, scallion and dried shrimp."),
    "Banh xeo": ("Bánh xèo", "Crispy turmeric crepe filled with shrimp, pork and bean sprouts."),
    "Bun bo Hue": ("Bún bò Huế", "Spicy lemongrass beef noodle soup from Hue."),
    "Bun dau mam tom": ("Bún đậu mắm tôm", "Rice vermicelli with fried tofu, pork and fermented shrimp paste."),
    "Bun mam": ("Bún mắm", "Vermicelli in a fermented fish broth with seafood and pork."),
    "Bun rieu": ("Bún riêu", "Vermicelli in a tomato broth with crab paste and tofu."),
    "Bun thit nuong": ("Bún thịt nướng", "Vermicelli with grilled pork, herbs, peanuts and fish sauce."),
    "Ca kho to": ("Cá kho tộ", "Fish caramelized and braised in a clay pot."),
    "Canh chua": ("Canh chua", "Sour soup with tamarind, pineapple, tomato and fish."),
    "Cao lau": ("Cao lầu", "Hoi An noodles with pork, greens and crispy crackers."),
    "Chao long": ("Cháo lòng", "Rice porridge with pork offal."),
    "Com tam": ("Cơm tấm", "Broken rice with grilled pork chop, egg meatloaf and fish sauce."),
    "Goi cuon": ("Gỏi cuốn", "Fresh rice paper rolls with shrimp, pork, herbs and vermicelli."),
    "Hu tieu": ("Hủ tiếu", "Clear pork broth noodle soup, a southern favorite."),
    "Mi quang": ("Mì Quảng", "Turmeric noodles from Quang Nam with a small amount of rich broth."),
    "Nem chua": ("Nem chua", "Fermented sour pork, usually wrapped in leaves."),
    "Pho": ("Phở", "Rice noodle soup with beef or chicken in a clear spiced broth."),
    "Xoi xeo": ("Xôi xéo", "Sticky rice with mung bean paste and fried shallots."),
}

MODELS = ["classical", "mlp", "cnn", "resnet50"]

MODEL_TITLES = {
    "classical": "Classical CV",
    "mlp": "MLP",
    "cnn": "CNN",
    "resnet50": "ResNet-50",
}


def checkpoint_path(key):
    return CHECKPOINT_DIR / (f"{key}.joblib" if key == "classical" else f"{key}.pt")


def device(name=None):
    import torch

    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
