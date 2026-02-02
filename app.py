# from flask import Flask, request, jsonify
# import base64
#
# app = Flask(__name__)
#
# @app.route('/aigc_face', methods=['POST'])
# def aigc_face():
#     try:
#         data = request.get_json()
#
#         # 验证Token（假设Token是 "securetoken123"）
#         token = request.headers.get('Token')
#         if token != 'securetoken123':
#             return jsonify({'error': 'Invalid Token'}), 403
#
#         gender = data.get('Gender')
#         ref_image_base64 = data.get('RefImage')
#         prompt = data.get('Prompt')
#
#         if not gender or not ref_image_base64 or not prompt:
#             return jsonify({'error': 'Missing parameters'}), 400
#
#         # 解码参考图片
#         ref_image = base64.b64decode(ref_image_base64)
#
#         # 这里可以添加对接AIGC捏脸服务的逻辑
#         # 比如，将性别、参考图片、参考文字发送到捏脸服务，并获取生成结果
#         # 模拟生成的捏脸数据（根据提供的结构）
#         generated_face_data = {
#             "FaceData": [
#                 {
#                     "Name": "面部塑形",
#                     "SubList": [
#                         {
#                             "Name": "印堂",
#                             "MetahumanValueList": [
#                                 {
#                                     "Name": "上下",
#                                     "MetahumanValue": {
#                                         "Type": "Float",
#                                         "Data": "0.5"
#                                     }
#                                 },
#                                 {
#                                     "Name": "前后",
#                                     "MetahumanValue": {
#                                         "Type": "Float",
#                                         "Data": "0.5"
#                                     }
#                                 }
#                             ]
#                         },
#                         {
#                             "Name": "颧骨",
#                             "MetahumanValueList": [
#                                 {
#                                     "Name": "上下",
#                                     "MetahumanValue": {
#                                         "Type": "Float",
#                                         "Data": "0.5"
#                                     }
#                                 },
#                                 {
#                                     "Name": "前后",
#                                     "MetahumanValue": {
#                                         "Type": "Float",
#                                         "Data": "0.5"
#                                     }
#                                 }
#                             ]
#                         }
#                     ]
#                 },
#                 {
#                     "Name": "面部美妆",
#                     "SubList": [
#                         {
#                             "Name": "肤色",
#                             "MetahumanValueList": [
#                                 {
#                                     "Name": "饱和度",
#                                     "MetahumanValue": {
#                                         "Type": "Float",
#                                         "Data": "0.5"
#                                     }
#                                 },
#                                 {
#                                     "Name": "明亮度",
#                                     "MetahumanValue": {
#                                         "Type": "Float",
#                                         "Data": "0.5"
#                                     }
#                                 }
#                             ]
#                         },
#                         {
#                             "Name": "腮红",
#                             "MetahumanValueList": [
#                                 {
#                                     "Name": "腮红样式",
#                                     "MetahumanValue": {
#                                         "Type": "Int",
#                                         "Data": "1"
#                                     }
#                                 },
#                                 {
#                                     "Name": "腮红颜色",
#                                     "MetahumanValue": {
#                                         "Type": "Int",
#                                         "Data": "2"
#                                     }
#                                 },
#                                 {
#                                     "Name": "腮红浓淡",
#                                     "MetahumanValue": {
#                                         "Type": "Float",
#                                         "Data": "0.5"
#                                     }
#                                 }
#                             ]
#                         }
#                     ]
#                 }
#             ]
#         }
#
#         result = {
#             'status': 'success',
#             'message': 'AIGC face generation completed',
#             'generated_face': generated_face_data
#         }
#
#         return jsonify(result), 200
#
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500
#
# if __name__ == '__main__':
#     app.run(debug=True)

from flask import Flask

app = Flask(__name__)
@app.route('/')
def hellow():
    return 'Hello World!'

if __name__ == '__main__':
    app.run()