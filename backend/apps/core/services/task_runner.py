from pathlib import Path
from threading import Thread

from django.core.files import File
from django.db import close_old_connections
from django.utils import timezone

from ..models import ProcessingTask
from .render_options import RenderOptions
from .task_service import TaskService


def _update_progress(task_id: int, progress: int) -> None:
    ProcessingTask.objects.filter(pk=task_id).update(progress=progress)


def _run_task(task_id: int) -> None:
    close_old_connections()
    task = ProcessingTask.objects.select_related('input_asset').get(pk=task_id)
    started_at = timezone.now()
    task.status = 'processing'
    task.progress = 5
    task.error_message = ''
    task.started_at = started_at
    task.finished_at = None
    task.elapsed_seconds = None
    task.save(
        update_fields=[
            'status',
            'progress',
            'error_message',
            'started_at',
            'finished_at',
            'elapsed_seconds',
            'updated_at',
        ]
    )

    try:
        render_options = RenderOptions(
            model_name=task.model_name,
            style_preset=task.style_preset,
            video_quality=task.video_quality,
            use_optical_flow=task.use_optical_flow,
            style_strength=task.style_strength,
            preserve_structure=task.preserve_structure,
        )
        result_path = TaskService.process_local_file(
            input_path=task.input_asset.file.path,
            media_type=task.input_asset.media_type,
            render_options=render_options,
            progress_callback=lambda value: _update_progress(task.id, value),
        )
        with open(result_path, 'rb') as fh:
            task.output_file.save(Path(result_path).name, File(fh), save=False)
        finished_at = timezone.now()
        task.status = 'completed'
        task.progress = 100
        task.error_message = ''
        task.finished_at = finished_at
        task.elapsed_seconds = (finished_at - started_at).total_seconds()
        task.save()
    except Exception as exc:
        finished_at = timezone.now()
        task.status = 'failed'
        task.error_message = str(exc)
        task.finished_at = finished_at
        task.elapsed_seconds = (finished_at - started_at).total_seconds()
        task.save(update_fields=['status', 'error_message', 'finished_at', 'elapsed_seconds', 'updated_at'])
    finally:
        close_old_connections()


def enqueue_task(task_id: int) -> None:
    worker = Thread(target=_run_task, args=(task_id,), daemon=True)
    worker.start()
