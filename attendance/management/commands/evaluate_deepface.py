"""Django management command to encode students with DeepFace CNN and build confusion matrices."""

from django.core.management.base import BaseCommand, CommandError

from attendance.deepface_service import run_deepface_evaluation_from_db
from attendance.face_engine import DEEPFACE_DETECTOR_BACKEND, DEEPFACE_MODEL_NAME, SIMILARITY_THRESHOLD


class Command(BaseCommand):
    help = 'Extract DeepFace CNN embeddings for all students and generate scikit-learn confusion matrices.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--threshold',
            type=float,
            default=SIMILARITY_THRESHOLD,
            help=f'Cosine similarity threshold (default: {SIMILARITY_THRESHOLD}).',
        )
        parser.add_argument(
            '--detector',
            type=str,
            default=DEEPFACE_DETECTOR_BACKEND,
            choices=['opencv', 'ssd', 'mtcnn', 'retinaface'],
            help=f'DeepFace detector backend (default: {DEEPFACE_DETECTOR_BACKEND}).',
        )
        parser.add_argument(
            '--aug-per-student',
            type=int,
            default=6,
            help='Augmented validation samples per student (default: 6).',
        )
        parser.add_argument(
            '--no-unknown',
            action='store_true',
            help='Exclude saved Unknown Person snapshots from open-set evaluation.',
        )

    def handle(self, *args, **options):
        threshold = max(0.1, min(float(options['threshold']), 0.99))
        detector = options['detector']
        aug = max(1, min(int(options['aug_per_student']), 30))
        include_unknown = not bool(options['no_unknown'])

        self.stdout.write(
            f'Running DeepFace ({DEEPFACE_MODEL_NAME}, detector={detector}, threshold={threshold})...'
        )
        try:
            report = run_deepface_evaluation_from_db(
                threshold=threshold,
                detector_backend=detector,
                val_aug_per_student=aug,
                include_unknown_captures=include_unknown,
            )
        except ValueError as exc:
            raise CommandError(str(exc)) from exc

        cm = report['confusion_matrix']
        bcm = report['binary_confusion_matrix']
        self.stdout.write(self.style.SUCCESS('DeepFace evaluation complete!'))
        self.stdout.write(f"  Model: {report['model_name']} ({report['architecture_family']})")
        self.stdout.write(f"  Total CNN Layers: {report['total_layers']} | Total Params: {report['total_parameters']:,}")
        self.stdout.write(f"  Updated Student Embeddings ({report['embedding_dim']}-D): {report['updated_embeddings_count']}")
        self.stdout.write(f"  Val Samples: {report['val_samples']} | Unknown Samples: {report['unknown_eval_samples']}")
        self.stdout.write(f"  Closed-Set Accuracy: {cm['accuracy']}% | Macro F1: {cm['macro_f1']}%")
        self.stdout.write(
            f"  Binary Verification -> TP={bcm['tp']} FP={bcm['fp']} FN={bcm['fn']} TN={bcm['tn']} "
            f"(FAR={bcm['far']}%, FRR={bcm['frr']}%)"
        )
        self.stdout.write('\nConfusion Matrix (Rows=Actual, Cols=Predicted):')
        labels = cm['labels']
        header = ' ' * 24 + '  '.join(f'{lbl[:10]:>10}' for lbl in labels)
        self.stdout.write(header)
        for i, row in enumerate(cm['matrix']):
            row_str = '  '.join(f'{val:>10}' for val in row)
            self.stdout.write(f'{labels[i][:22]:<24}{row_str}')
