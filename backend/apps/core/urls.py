from django.urls import path

from .views import HealthView, TaskCreateView, TaskDetailView, TaskHistoryClearView

urlpatterns = [
    path('health/', HealthView.as_view(), name='health'),
    path('tasks/', TaskCreateView.as_view(), name='task-create'),
    path('tasks/clear-history/', TaskHistoryClearView.as_view(), name='task-clear-history'),
    path('tasks/<int:task_id>/', TaskDetailView.as_view(), name='task-detail'),
]
