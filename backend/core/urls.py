from django.contrib import admin
from django.urls import path

from api.views import ask, upload

urlpatterns = [
path("admin/", admin.site.urls),
path("api/upload/", upload),
path("api/ask/", ask),
]