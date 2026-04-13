from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0003_processingtask_video_quality'),
    ]

    operations = [
        migrations.AddField(
            model_name='processingtask',
            name='elapsed_seconds',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='processingtask',
            name='finished_at',
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='processingtask',
            name='started_at',
            field=models.DateTimeField(blank=True, null=True),
        ),
    ]
