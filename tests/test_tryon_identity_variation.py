from PIL import Image

from app.core.flow_b.tryon_stylist import _determine_dynamic_pose
from app.core.pipeline.virtual_tryon import prepare_face_identity_ref


def test_auto_pose_varies_without_inventing_garments_or_props():
    garments = [{"title": "Narrow ankle-length skirt", "role": "bottom"}]
    poses = [_determine_dynamic_pose("female", "casual", garments, [], pose_variant=index)
             for index in range(4)]
    assert len(set(poses)) == 4
    assert all("Narrow ankle-length skirt" in pose for pose in poses)
    assert all("only if visibly present" in pose for pose in poses)
    assert all("face near frontal" in pose for pose in poses)


def test_dark_identity_reference_keeps_original_central_skin_pixels():
    source = Image.new("RGB", (600, 600), (60, 40, 30))
    reference = prepare_face_identity_ref(source, [200, 200, 800, 800])
    assert reference.getpixel((reference.width // 2, reference.height // 2)) == (60, 40, 30)
