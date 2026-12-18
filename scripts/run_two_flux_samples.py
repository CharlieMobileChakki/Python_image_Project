from pathlib import Path
from dotenv import load_dotenv
root = Path(__file__).resolve().parents[1]
load_dotenv(root / '.env')
from app.core.tryon.pipeline import process_virtual_tryon_pipeline
from app.integrations.flux1.models import DEFAULT_TRYON_MODEL

out_dir = root / 'outputs' / 'sample_verification'
out_dir.mkdir(parents=True, exist_ok=True)
cases = [
    ('male', root / 'samples/face image/face sample.jpeg', root / 'samples/dress/white shirt.jpeg', root / 'samples/pose/man pose/Minimalist Beige Casual Business Mannequin-5.png', 'top'),
    ('female', root / 'samples/face image/face.jpeg', root / 'samples/dress/Embroidered Orange-Red Bridal Saree Ensemble.png', root / 'samples/pose/womanpose/8.png', 'full_body'),
]
for gender, avatar_path, garment_path, pose_path, role in cases:
    target = out_dir / f'{gender}_tryon.png'
    def progress(stage, details, target=target):
        if stage == 'Candidate rendered' and details.get('candidate') is not None:
            details['candidate'].save(target, format='PNG')
    try:
        result = process_virtual_tryon_pipeline(
            avatar_bytes=avatar_path.read_bytes(),
            garment_entries=[{'bytes': garment_path.read_bytes(), 'filename': garment_path.name, 'role_hint': role}],
            max_combinations=1,
            occasion='smart_casual' if gender == 'male' else 'ethnic',
            photography_style='studio',
            pose_preference='standing',
            quality_preset='auto',
            pose_prompt='Use this full-body standing pose and framing. Preserve the avatar face. Show the person from head to feet with space around the full figure; garment hem may naturally cover footwear.' if gender == 'female' else 'Use this full-body standing pose and framing. Preserve the avatar face. Show the person from head to both shoes with space around the full figure.',
            benchmark_models=(DEFAULT_TRYON_MODEL,),
            pose_reference_bytes=pose_path.read_bytes(),
            benchmark_pose_modes=('text',),
            progress=progress,
        )
        record = result.get('models', [{}])[0]
        print({'case': gender, 'attempted': record.get('attempted'), 'generated': record.get('generated'), 'accepted': record.get('accepted'), 'credits': record.get('credits'), 'estimated_credits': record.get('estimated_credits'), 'error': record.get('error'), 'saved': str(target) if target.exists() else None, 'native_size': record.get('native_size'), 'final_size': record.get('final_size')})
    except Exception as exc:
        print({'case': gender, 'pipeline_error': str(exc)[:400], 'saved': str(target) if target.exists() else None})
