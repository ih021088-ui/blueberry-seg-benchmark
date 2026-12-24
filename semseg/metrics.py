import torch

class Metrics:
    def __init__(self, num_classes, ignore_label, device):
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.device = device
        self.hist = torch.zeros(num_classes, num_classes).to(device)

    def update(self, pred, target):
        """
        어떤 이상한 데이터(8, 9, 등등)가 들어와도
        에러를 내지 않고 강제로 걸러내는 강력한 함수
        """
        # 1. 1차원으로 펴기
        if pred.dim() > 1: pred = pred.view(-1)
        if target.dim() > 1: target = target.view(-1)

        # ----------------------------------------------------------------------
        # [강제 필터링] 
        # 0(배경), 1(블루베리) 이외의 모든 숫자는 계산에서 제외합니다.
        # 8이든 9든 여기서 다 걸러집니다.
        # ----------------------------------------------------------------------
        keep = (target != self.ignore_label) & \
               (target >= 0) & \
               (target < self.num_classes)  # ★ 2보다 큰 숫자(8)는 여기서 False가 됨

        # 유효한 것만 뽑기
        valid_pred = pred[keep]
        valid_target = target[keep]

        # 계산할 게 없으면 패스
        if len(valid_target) == 0:
            return

        # 인덱스 계산
        idx = valid_target * self.num_classes + valid_pred
        
        # bincount 계산
        count = torch.bincount(idx, minlength=self.num_classes**2)

        # ★ [안전장치] 혹시라도 길이가 길어지면 잘라버림
        if count.numel() > self.num_classes**2:
            count = count[:self.num_classes**2]

        # 히스토그램 업데이트
        self.hist += count.view(self.num_classes, self.num_classes)

    def compute_iou(self):
        ious = torch.diag(self.hist) / (self.hist.sum(0) + self.hist.sum(1) - torch.diag(self.hist))
        miou = ious[~ious.isnan()].mean().item()
        ious = ious.tolist()
        return ious, miou

    def compute_pixel_acc(self):
        acc = torch.diag(self.hist).sum() / self.hist.sum()
        class_total = self.hist.sum(1)
        class_total[class_total == 0] = 1 # 0 나누기 방지
        macc = (torch.diag(self.hist) / class_total).mean()
        return acc.item(), macc.item()
        
    def compute_f1(self):
        denominator = self.hist.sum(0) + self.hist.sum(1)
        denominator[denominator == 0] = 1 # 0 나누기 방지
        f1 = 2 * torch.diag(self.hist) / denominator
        mf1 = f1[~f1.isnan()].mean().item()
        f1 = f1.tolist()
        return f1, mf1

    def compute_precision(self):
        # Precision = TP / (TP + FP) = diag / col_sum (예측 기준)
        pred_total = self.hist.sum(0)
        pred_total[pred_total == 0] = 1  # 0 나누기 방지
        precision = torch.diag(self.hist) / pred_total
        mprecision = precision[~precision.isnan()].mean().item()
        precision = precision.tolist()
        return precision, mprecision

    def compute_recall(self):
        # Recall = TP / (TP + FN) = diag / row_sum (실제 기준)
        target_total = self.hist.sum(1)
        target_total[target_total == 0] = 1  # 0 나누기 방지
        recall = torch.diag(self.hist) / target_total
        mrecall = recall[~recall.isnan()].mean().item()
        recall = recall.tolist()
        return recall, mrecall