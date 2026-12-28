from django.db import migrations, models

import robot_core.models


def upgrade_legacy_default_prompts(apps, schema_editor):
    RobotDevice = apps.get_model("robot_core", "RobotDevice")
    for device in RobotDevice.objects.all():
        current = (device.system_prompt or "").strip()
        if not current or current in robot_core.models.LEGACY_DEFAULT_SYSTEM_PROMPTS:
            device.system_prompt = robot_core.models.DEFAULT_SYSTEM_PROMPT
            device.save(update_fields=["system_prompt"])


class Migration(migrations.Migration):

    dependencies = [
        ("robot_core", "0001_initial"),
    ]

    operations = [
        migrations.AlterField(
            model_name="robotdevice",
            name="system_prompt",
            field=models.TextField(default=robot_core.models.DEFAULT_SYSTEM_PROMPT),
        ),
        migrations.RunPython(
            upgrade_legacy_default_prompts,
            reverse_code=migrations.RunPython.noop,
        ),
    ]
