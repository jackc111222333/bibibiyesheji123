from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0004_processingtask_timing_fields'),
    ]

    operations = [
        migrations.AddField(
            model_name='processingtask',
            name='use_optical_flow',
            field=models.BooleanField(default=True),
        ),
    ]
