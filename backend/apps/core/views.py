from pathlib import Path

from django.conf import settings
from django.core.paginator import EmptyPage, Paginator
from django.db import transaction
from django.shortcuts import get_object_or_404, render
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import MediaAsset, ProcessingTask
from .serializers import ProcessingTaskSerializer
from .services.task_runner import enqueue_task


def index_view(request):
    return render(request, 'index.html')


def _safe_delete_media_file(field_file) -> bool:
    if not field_file:
        return False

    try:
        file_path = Path(field_file.path).resolve()
        media_root = Path(settings.MEDIA_ROOT).resolve()
    except Exception:
        return False

    if media_root not in file_path.parents:
        return False
    if not file_path.exists() or not file_path.is_file():
        return False

    try:
        file_path.unlink()
        return True
    except OSError:
        return False


class HealthView(APIView):
    def get(self, request):
        return Response({'status': 'ok', 'message': 'cartoonization backend ready'})


class TaskCreateView(APIView):
    parser_classes = [MultiPartParser, FormParser]

    def get(self, request):
        try:
            page = int(request.query_params.get('page', 1))
        except ValueError:
            return Response({'detail': 'invalid page'}, status=status.HTTP_400_BAD_REQUEST)

        page = max(1, page)
        queryset = ProcessingTask.objects.select_related('input_asset').order_by('-created_at')
        paginator = Paginator(queryset, 10)

        try:
            page_obj = paginator.page(page)
        except EmptyPage:
            page_obj = paginator.page(paginator.num_pages if paginator.num_pages > 0 else 1)

        serializer = ProcessingTaskSerializer(page_obj.object_list, many=True, context={'request': request})
        return Response({
            'results': serializer.data,
            'page': page_obj.number,
            'page_size': 10,
            'total': paginator.count,
            'total_pages': paginator.num_pages,
            'has_previous': page_obj.has_previous(),
            'has_next': page_obj.has_next(),
        })

    def post(self, request):
        upload = request.FILES.get('file')
        if upload is None:
            return Response({'detail': 'file is required'}, status=status.HTTP_400_BAD_REQUEST)

        media_type = request.data.get('media_type', 'image')
        model_name = request.data.get('model_name', 'auto')
        style_preset = request.data.get('style_preset', 'japanese_anime')
        video_quality = request.data.get('video_quality', '1080p')
        use_optical_flow_raw = str(request.data.get('use_optical_flow', 'true')).strip().lower()
        try:
            style_strength = float(request.data.get('style_strength', 0.85))
            preserve_structure = float(request.data.get('preserve_structure', 0.5))
        except ValueError:
            return Response({'detail': 'invalid numeric parameter'}, status=status.HTTP_400_BAD_REQUEST)
        if use_optical_flow_raw not in {'true', 'false', '1', '0', 'yes', 'no', 'on', 'off'}:
            return Response({'detail': 'invalid use_optical_flow'}, status=status.HTTP_400_BAD_REQUEST)
        use_optical_flow = use_optical_flow_raw in {'true', '1', 'yes', 'on'}

        if media_type not in {'image', 'video'}:
            return Response({'detail': 'invalid media_type'}, status=status.HTTP_400_BAD_REQUEST)
        if model_name not in {
            'auto',
            'animegan',
            'animegan_epoch10',
            'face_portrait_v2',
            'animegan_oil_epoch15',
            'animegan_oil_epoch19',
            'cartoongan',
        }:
            return Response({'detail': 'invalid model_name'}, status=status.HTTP_400_BAD_REQUEST)
        if media_type == 'video' and model_name == 'face_portrait_v2':
            return Response({'detail': 'face_portrait_v2 only supports image tasks'}, status=status.HTTP_400_BAD_REQUEST)
        if style_preset not in {'japanese_anime', 'american_comic', 'oil_painting'}:
            return Response({'detail': 'invalid style_preset'}, status=status.HTTP_400_BAD_REQUEST)
        if video_quality not in {'original', '1080p', '720p'}:
            return Response({'detail': 'invalid video_quality'}, status=status.HTTP_400_BAD_REQUEST)

        asset = MediaAsset.objects.create(file=upload, media_type=media_type)
        task = ProcessingTask.objects.create(
            input_asset=asset,
            model_name=model_name,
            style_preset=style_preset,
            video_quality=video_quality,
            use_optical_flow=use_optical_flow,
            style_strength=max(0.0, min(1.0, style_strength)),
            preserve_structure=max(0.0, min(1.0, preserve_structure)),
            status='pending',
            progress=0,
        )
        enqueue_task(task.id)
        serializer = ProcessingTaskSerializer(task, context={'request': request})
        return Response(serializer.data, status=status.HTTP_202_ACCEPTED)


class TaskDetailView(APIView):
    def get(self, request, task_id: int):
        task = get_object_or_404(ProcessingTask.objects.select_related('input_asset'), pk=task_id)
        serializer = ProcessingTaskSerializer(task, context={'request': request})
        return Response(serializer.data)


class TaskHistoryClearView(APIView):
    def post(self, request):
        tasks = list(
            ProcessingTask.objects.select_related('input_asset').only(
                'id',
                'output_file',
                'input_asset',
                'input_asset__file',
            )
        )
        if not tasks:
            return Response({'deleted_tasks': 0, 'deleted_media_files': 0})

        asset_ids = {task.input_asset_id for task in tasks if task.input_asset_id}
        deleted_media_files = 0

        for task in tasks:
            if _safe_delete_media_file(task.output_file):
                deleted_media_files += 1
            if task.input_asset and _safe_delete_media_file(task.input_asset.file):
                deleted_media_files += 1

        with transaction.atomic():
            ProcessingTask.objects.all().delete()
            if asset_ids:
                MediaAsset.objects.filter(id__in=asset_ids).delete()

        return Response({
            'deleted_tasks': len(tasks),
            'deleted_media_files': deleted_media_files,
        })
