from django.db import models


class MediaAsset(models.Model):
    MEDIA_TYPES = (
        ('image', 'Image'),
        ('video', 'Video'),
    )

    file = models.FileField(upload_to='inputs/%Y/%m/%d/')
    media_type = models.CharField(max_length=16, choices=MEDIA_TYPES)
    created_at = models.DateTimeField(auto_now_add=True)


class ProcessingTask(models.Model):
    STATUS_CHOICES = (
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    )
    MODEL_CHOICES = (
        ('auto', 'Auto Select By Style'),
        ('animegan', 'AnimeGAN2 (epoch_019)'),
        ('animegan_epoch10', 'AnimeGAN2 (epoch_010)'),
        ('face_portrait_v2', 'Face Portrait v2'),
        ('animegan_oil_epoch15', 'Oil AnimeGAN2 (epoch_015)'),
        ('animegan_oil_epoch19', 'Oil AnimeGAN2 (epoch_019)'),
        ('cartoongan', 'CartoonGAN (epoch_016)'),
    )
    STYLE_CHOICES = (
        ('japanese_anime', 'Japanese Anime'),
        ('american_comic', 'American Comic'),
        ('oil_painting', 'Oil Painting'),
    )
    VIDEO_QUALITY_CHOICES = (
        ('original', 'Original'),
        ('1080p', '1080p'),
        ('720p', '720p'),
    )

    input_asset = models.ForeignKey(MediaAsset, on_delete=models.CASCADE, related_name='tasks')
    output_file = models.FileField(upload_to='outputs/%Y/%m/%d/', blank=True)
    model_name = models.CharField(max_length=32, choices=MODEL_CHOICES, default='auto')
    style_preset = models.CharField(max_length=32, choices=STYLE_CHOICES, default='japanese_anime')
    video_quality = models.CharField(max_length=16, choices=VIDEO_QUALITY_CHOICES, default='1080p')
    use_optical_flow = models.BooleanField(default=True)
    style_strength = models.FloatField(default=0.85)
    preserve_structure = models.FloatField(default=0.5)
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default='pending')
    progress = models.PositiveSmallIntegerField(default=0)
    error_message = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    elapsed_seconds = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f'Task#{self.pk}({self.model_name}/{self.style_preset})'

