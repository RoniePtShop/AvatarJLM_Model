import os 
import os.path
import argparse
import logging
import torch
from collections import defaultdict
from torch.utils.data import DataLoader
from utils import utils_logger
from utils import utils_option as option # utils_option.py 모듈(객체)을 option이라는 alias로 부르겠다.
from data.select_dataset import define_Dataset
from models.select_model import define_Model
from utils.utils_metric import penetration_error, floating_error, skating_error
#from utils import utils_visualize as vis   # 시각화는 유니티로

# test.py의 핵심 역할은 테스트를 할 때 필요한 정보들(체크 포인트, 모델 선택(Avatar jlm 모델), 테스트에 넣을 모델 등)을 
# 가장 아래 if __name__ == '__main__': 에서 사용자의 명령줄을 파싱 받아 사용자 마음대로 선택하여 테스트 시키는 역할을 맡고 있다.

def evaluate(opt, logger, model, test_loader, epoch=0, save_animation=False):
    error_dict = defaultdict(list)
    for index, test_data in enumerate(test_loader):
        logger.info("testing the sample {}/{}".format(index, len(test_loader)))
        model.feed_data(test_data, test=True)
        model.test()

        body_parms_pred = model.current_prediction()
        body_parms_gt = model.current_gt()
        predicted_angle = body_parms_pred['pose_body']
        predicted_position = body_parms_pred['position']
        gt_angle = body_parms_gt['pose_body']
        gt_position = body_parms_gt['position']
        predicted_angle = predicted_angle.reshape(body_parms_pred['pose_body'].shape[0],-1,3)                    
        gt_angle = gt_angle.reshape(body_parms_gt['pose_body'].shape[0],-1,3)

        # vis -> 깃 허브 원본 방식
        # if save_animation:
        #     if index in [0, 10, 20]:
        #         print(f'[INFO] Saving animation of sequence-{index}...')
        #         video_dir = os.path.join(opt['path']['images'], str(index))
        #         if not os.path.exists(video_dir):
        #             os.makedirs(video_dir)
        #         save_video_path_gt = os.path.join(video_dir, 'gt.avi')
        #         if not os.path.exists(save_video_path_gt):
        #             vis.save_animation(body_pose=body_parms_gt['body'], savepath=save_video_path_gt, bm = model.bm, fps=60, resolution = (800,800))
        #         save_video_path = os.path.join(video_dir, '{:d}.avi'.format(epoch))
        #         vis.save_animation(body_pose=body_parms_pred['body'], savepath=save_video_path, bm = model.bm, fps=60, resolution = (800,800))

        # 유니티용 obj 파일 생성 코드
        if index == 0:
            import numpy as np

            export_dir = os.path.join(opt['path']['task'], 'unity_export_0000')
            os.makedirs(export_dir, exist_ok=True)

            joints_np = predicted_position.detach().cpu().numpy()
            np.savez(
                os.path.join(export_dir, 'pred_0000.npz'),
                joints=joints_np,
                pose_body=body_parms_pred['pose_body'].detach().cpu().numpy(),
                root_orient=body_parms_pred['root_orient'].detach().cpu().numpy(),
                trans=body_parms_pred['trans'].detach().cpu().numpy(),
            )

            verts_np = body_parms_pred['vertex'].detach().cpu().numpy()
            bm = getattr(model, 'bm', None)
            faces_np = None
            if bm is not None and hasattr(bm, 'f'):
                f_attr = bm.f
                faces_np = (
                    f_attr.detach().cpu().numpy()
                    if hasattr(f_attr, 'detach')
                    else np.asarray(f_attr)
                )

            if faces_np is not None:
                for t in range(verts_np.shape[0]):
                    obj_path = os.path.join(export_dir, f'frame_{t:04d}.obj')
                    with open(obj_path, 'w') as f:
                        for v in verts_np[t]:
                            f.write(f'v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n')
                        for tri in faces_np:
                            f.write(f'f {int(tri[0])+1} {int(tri[1])+1} {int(tri[2])+1}\n')


        # local position error
        pos_error_ = torch.mean(torch.sqrt(torch.sum(torch.square(gt_position-predicted_position),axis=-1))) * 100
        error_dict['MPJPE'].append(pos_error_)

        # rotation error
        rot_error_ = torch.mean(torch.absolute(gt_angle-predicted_angle)) * 57.2958
        error_dict['MPJRE'].append(rot_error_)

        # velocity error
        gt_velocity = (gt_position[1:,...] - gt_position[:-1,...]) * 60
        predicted_velocity = (predicted_position[1:,...] - predicted_position[:-1,...]) * 60
        vel_error_ = torch.mean(torch.sqrt(torch.sum(torch.square(gt_velocity-predicted_velocity),axis=-1))) * 100
        error_dict['MPJVE'].append(vel_error_)

        # jitter - prediction
        joint_p = predicted_position.reshape(-1, 22, 3)
        f = 60
        jitter_pred_ = ((joint_p[3:] - 3 * joint_p[2:-1] + 3 * joint_p[1:-2] - joint_p[:-3]) * (f ** 3)).norm(dim=2).mean() / 100
        error_dict['Jitter'].append(jitter_pred_)

        # jitter - gt
        joint_t = gt_position.reshape(-1, 22, 3)
        jitter_gt_ = ((joint_t[3:] - 3 * joint_t[2:-1] + 3 * joint_t[1:-2] - joint_t[:-3]) * (f ** 3)).norm(dim=2).mean() / 100
        error_dict['Jitter_GT'].append(jitter_gt_)

        # penetration error 
        pen_error_ = penetration_error(predicted_position, body_parms_gt['floor_height']) * 100
        error_dict['Penetration'].append(pen_error_)

        # floating error 
        float_error_ = floating_error(predicted_position, body_parms_gt['floor_height']) * 100
        error_dict['Floating'].append(float_error_)
        
        # ground error 
        error_dict['Ground'].append(pen_error_ + float_error_)

        # skating error
        skate_error_ = skating_error(predicted_position, gt_position) * 100
        error_dict['Skate'].append(skate_error_)

        # local hands position error
        pos_error_hands_ = torch.mean(torch.sqrt(torch.sum(torch.square(gt_position-predicted_position),axis=-1))[...,[20,21]]) * 100
        error_dict['H-PE'].append(pos_error_hands_)

        # upper joints error
        upper_joint_index = [0, 3, 6, 9, 13, 14, 12, 15, 16, 17, 18, 19, 20, 21]
        upper_error_ = torch.mean(torch.sqrt(torch.sum(torch.square(gt_position-predicted_position),axis=-1))[:, upper_joint_index]) * 100
        error_dict['U-PE'].append(upper_error_)

        # lower joints error
        lower_joint_index = [1, 2, 4, 5, 7, 8, 10, 11]
        lower_error_ = torch.mean(torch.sqrt(torch.sum(torch.square(gt_position-predicted_position),axis=-1))[:, lower_joint_index]) * 100
        error_dict['L-PE'].append(lower_error_)


        avg_error = {k: float((sum(v) / len(v)).detach().cpu().numpy()) for k, v in error_dict.items()}

        task = opt['task']
        info = f'[{task}][epoch-{epoch}]: '
        for k, v in avg_error.items():
            info += str(k) + ':' + str(v) + ', '

        # testing log
        logger.info(info)
    return avg_error

def main(opt, save_animation=False):
    paths = (path for key, path in opt['path'].items() if 'pretrained' not in key)
    if isinstance(paths, str):
        os.makedirs(paths, exist_ok=True)
    else:
        for path in paths:
            os.makedirs(path, exist_ok=True)

    option.save(opt)
    opt = option.dict_to_nonedict(opt)

    logger_name = 'test'
    utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
    logger = logging.getLogger(logger_name)

    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'test':
            test_set = define_Dataset(dataset_opt)
            test_loader = DataLoader(test_set, batch_size=dataset_opt['dataloader_batch_size'],
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
        elif phase == 'train':
            continue
        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)


    model = define_Model(opt)
    model.init_test()

    _ = evaluate(opt, logger, model, test_loader, save_animation=save_animation)

# test.py를 직접 실행하면 __name__ == '__main__':가 true가 되어 아래 문장들이 실행된다.
if __name__ == '__main__':
    # 명령줄(CLI) 인자를 해석하고 검증할 ArgumentParser 파서 객체를 생성한다.
    parser = argparse.ArgumentParser()

    # parser 객체에 add_argument() 함수로 규칙 부여
    parser.add_argument('--opt', type=str, default='./options/opt_ajlm.json', help='Path to option JSON file.') # --opt: 설정 JSON 파일 경로 (문자열로 받으며, 생략 시 './options/opt_ajlm.json' 기본값 사용)
    parser.add_argument('--task', type=str, default='AvatarJLM', help='Experiment name.')
    parser.add_argument('--protocol', type=str, choices=['1', '2', '3', 'real'], required=True, help='Protocol.') # --protocol: 평가 프로토콜 (['1', '2', '3', 'real'] 중 하나여야 하며, 생략 불가한 필수 인자)
    parser.add_argument('--checkpoint', type=str, required=True, help='Trained model weights.')
    parser.add_argument('--vis', action="store_true", help='Save animation.')

    # 등록한 규칙대로 실제 명령줄 입력을 파싱·검증해, 각 옵션을 속성으로 담은 args(Namespace) 객체를 만든다.
    args = parser.parse_args() # 실제 사용자가 명령줄로 직접 입력한 값을 처음 받아서 담는 객체는 args이다.
    
    # option(utils_option.py) 모듈의 parse()를 호출해 args.opt의 JSON 설정과 CLI 인자(args)를 합쳐
    # 테스트 모드(is_train=False)용 설정 딕셔너리 opt를 생성한다.
    opt = option.parse(args.opt, args, is_train=False) # args.opt에는 `--opt` or '--task'...를 생략했을 때 default 값이 반환되고, args 객체에는 나중에 사용자가 명령줄로 기입한 것들이 argument 속성에 저장되어 있다.

    # 파싱된 설정 딕셔너리 opt와 시각화 여부(args.vis)를 넘겨 실제 평가/추론 메인 로직을 실행한다.
    main(opt, args.vis)