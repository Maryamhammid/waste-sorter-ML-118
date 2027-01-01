from PIL import Image, ImageDraw

from src.boxes_data import bower_class, fingerprint, yolo_line


def test_yolo_line_is_centre_and_size():
    # A plastic box (class 4) on the left half of a 200 x 100 photo.
    assert yolo_line("plastic", 0, 0, 100, 100, 200, 100) == "4 0.25000 0.50000 0.50000 1.00000"


def test_box_outside_the_photo_is_cut_or_dropped():
    assert yolo_line("glass", -50, 0, 100, 100, 100, 100) == "1 0.50000 0.50000 1.00000 1.00000"
    assert yolo_line("glass", 120, 0, 150, 100, 100, 100) is None


def test_bower_names():
    assert bower_class("Glass - Coloured", "Bottle") == "glass"
    assert bower_class("Hazardous Waste", "Battery") == "battery"
    assert bower_class("Composite", "Gable Top Carton") == "cardboard"
    assert bower_class("Textiles", "Other") is None


def test_a_turned_photo_has_the_same_fingerprint():
    photo = Image.new("RGB", (90, 90), "white")
    ImageDraw.Draw(photo).polygon([(10, 10), (80, 30), (20, 70)], fill="black")
    other = Image.new("RGB", (90, 90), "white")
    ImageDraw.Draw(other).ellipse([50, 50, 85, 60], fill="black")
    assert fingerprint(photo) == fingerprint(photo.rotate(90)) != fingerprint(other)
