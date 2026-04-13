const submitBtn = document.getElementById('submitBtn');
const resultBox = document.getElementById('resultBox');

submitBtn.addEventListener('click', async () => {
  const fileInput = document.getElementById('fileInput');
  const mediaType = document.getElementById('mediaType').value;
  const modelName = document.getElementById('modelName').value;
  const file = fileInput.files[0];

  if (!file) {
    resultBox.textContent = '请选择文件';
    return;
  }

  const formData = new FormData();
  formData.append('file', file);
  formData.append('media_type', mediaType);
  formData.append('model_name', modelName);

  resultBox.textContent = '处理中...';

  try {
    const response = await fetch('http://127.0.0.1:8000/api/tasks/', {
      method: 'POST',
      body: formData,
    });
    const data = await response.json();
    resultBox.textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    resultBox.textContent = `请求失败: ${error}`;
  }
});
