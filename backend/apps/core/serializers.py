from rest_framework import serializers
from .models import MediaAsset, ProcessingTask


class MediaAssetSerializer(serializers.ModelSerializer):
    class Meta:
        model = MediaAsset
        fields = ['id', 'file', 'media_type', 'created_at']


class ProcessingTaskSerializer(serializers.ModelSerializer):
    input_asset = MediaAssetSerializer(read_only=True)
    output_url = serializers.SerializerMethodField()

    class Meta:
        model = ProcessingTask
        fields = [
            'id',
            'input_asset',
            'output_file',
            'output_url',
            'model_name',
            'style_preset',
            'video_quality',
            'use_optical_flow',
            'style_strength',
            'preserve_structure',
            'status',
            'progress',
            'error_message',
            'started_at',
            'finished_at',
            'elapsed_seconds',
            'created_at',
            'updated_at',
        ]

    def get_output_url(self, obj):
        if not obj.output_file:
            return None
        request = self.context.get('request')
        url = obj.output_file.url
        return request.build_absolute_uri(url) if request else url
